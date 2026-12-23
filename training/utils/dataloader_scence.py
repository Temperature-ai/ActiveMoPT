import json
import cv2
import numpy as np
import torch
import pickle
from pathlib import Path
from PIL import Image
from torch.utils.data.dataset import Dataset
import random
from utils.utils import cvtColor, preprocess_input
from utils.prompt_schedule import validation_prompt_schedule
from utils.policy_manifest import audit_manifest_v3, index_data_targets
from tqdm import tqdm

class LAMDataset_Scence(Dataset):
    def __init__(self,
                 root_path,
                 data_lines,
                 input_shape_reimg,
                 input_shape_qimg,
                 local_batch,
                 train,
                 random_prompts,
                 prompt_mode='all',
                 min_views=1,
                 max_views=4,
                 local_rank=0,
                 world_size=1,
                 oracle_manifest=None
                 ):
        super(LAMDataset_Scence, self).__init__()

        self.data_lines = data_lines
        self.root_path = root_path
        self.oracle_records, self.oracle_targets = self._load_oracle_manifest(oracle_manifest)
        self.oracle_mode = self.oracle_records is not None
        self.input_shape_reimg = input_shape_reimg
        self.input_shape_qimg = input_shape_qimg
        self.local_batch = local_batch
        self.min_views = min_views
        self.max_views = max_views if max_views is not None else local_batch
        self.local_rank = local_rank
        self.world_size = world_size
        self.epoch = 0

        self.train = train
        self.prompt_mode = self._normalize_prompt_mode(prompt_mode)
        self.random_prompts = random_prompts or self.prompt_mode == 'random'
        self.prompts = ['point', 'box', 'text']

        if self.oracle_mode:
            self.available_views_by_scene = {}
            for line in self.data_lines:
                self.available_views_by_scene.setdefault(line['satellite_image_path'], set()).add(line['drone_image_path'])
            self.length = len(self.oracle_records)
            print(f'Oracle manifest loaded: {self.length} fixed 2-view samples')
        else:
            print('Building scences')
            self.scences = np.unique([p['satellite_image_path'] for p in self.data_lines])
            scence_lines = {}
            for sc in tqdm(self.scences):
                scence_lines[sc] = []
                for p in self.data_lines:
                    if p['satellite_image_path'] == sc:
                        scence_lines[sc].append(p)
            self.scence_data_lines = scence_lines
            print('Scences completed !')

            self.length = len(self.scence_data_lines)

        if self.random_prompts and not self.train:
            self.val_prompts_list = validation_prompt_schedule(self.length)

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.oracle_mode:
            return
        np.random.seed(epoch)
        np.random.shuffle(self.scences)

    def __getitem__(self, index):
        index = index % self.length
        if self.train:
            if self.oracle_mode:
                select_scence_lines, main_line = self._oracle_lines(index)
                return self._build_oracle_item(select_scence_lines, main_line, index)
            else:
                select_scence = self.scences[index]
                scene_lines = self.scence_data_lines[select_scence]

                M = min(self.local_batch, len(scene_lines))
                x = random.randint(self.min_views,
                                   min(self.max_views, len(scene_lines)))

                main_lines = random.sample(scene_lines, M)

                pairs = []
                for main_line in main_lines:
                    pair = [main_line]
                    for _ in range(x - 1):
                        pair.append(random.choice(scene_lines))
                    pairs.append(pair)

                return self._build_pair_aware_item(pairs, select_scence, index)

        return q_imgs, re_imgs, q_xys, q_boxes, targets, re_masks, texts, queryimg_names, rsimg_names, indexes

    def _load_oracle_manifest(self, oracle_manifest):
        if oracle_manifest is None or oracle_manifest == '':
            return None, {}
        if isinstance(oracle_manifest, (str, Path)):
            with open(oracle_manifest, 'rb') as handle:
                manifest = pickle.load(handle)
        else:
            manifest = oracle_manifest
        if not isinstance(manifest, dict) or 'records' not in manifest:
            raise ValueError("Oracle-mode training refuses legacy manifests without v3 target_id metadata")
        metadata = manifest.get('metadata', {})
        data_path = Path(self.root_path) / str(metadata.get('data_file', ''))
        if not data_path.is_file():
            raise ValueError(f"Oracle manifest source data file is unavailable for v3 verification: {data_path}")
        audit_manifest_v3(manifest, oracle_manifest, data_path=data_path)
        target_index = index_data_targets(self.data_lines, metadata['data_file'])
        records = list(manifest['records'])
        for record in records:
            target_id = record['target_id']
            if target_id not in target_index:
                raise ValueError(f"Oracle manifest target_id is absent from supplied data lines: {target_id}")
        return records, target_index

    def _oracle_lines(self, index):
        record = self.oracle_records[index]
        target_id = record['target_id']
        main_line, _, source_row_index, annotation_index = self.oracle_targets[target_id]
        if int(record['source_row_index']) != source_row_index or int(record['annotation_index']) != annotation_index:
            raise ValueError(f"Oracle record raw target mismatch for {target_id}")
        sat_path = main_line['satellite_image_path']
        view_paths = record.get('view_paths')
        if view_paths is None:
            view_paths = record.get('trajectory_view_paths')
        if len(view_paths) != 2 or view_paths[0] is None or view_paths[1] is None:
            raise ValueError(f"Oracle manifest record {index} must contain exactly two view paths")

        view_lines = []
        for view_path in view_paths:
            if view_path not in self.available_views_by_scene.get(sat_path, set()):
                raise KeyError(f"Oracle view not found in training data: satellite={sat_path}, drone={view_path}")
            # Extra views intentionally inherit the primary target annotation.
            # Their own row may describe a different object.
            view_line = dict(main_line)
            view_line['drone_image_path'] = view_path
            view_lines.append(view_line)
        return view_lines, main_line

    def _build_oracle_item(self, select_scence_lines, main_line, index):
        q_imgs = []
        main_q_xy = None
        main_q_box = None
        main_text = None
        queryimg_names, rsimg_names = [], []
        for data_line in select_scence_lines:
            q_img, q_xy, q_box, text, queryimg_name, rsimg_name = self.get_random_data(self.root_path,
                                                                                       data_line,
                                                                                       self.input_shape_qimg,
                                                                                       random=False,
                                                                                       query=True)
            q_img = np.transpose(preprocess_input(np.array(q_img, dtype=np.float32)), (2, 0, 1))
            q_imgs.append(q_img)
            queryimg_names.append(queryimg_name)
            rsimg_names.append(rsimg_name)
            if len(q_imgs) == 1:
                main_q_xy = np.array(q_xy, dtype=np.float32)
                main_q_box = np.array(q_box, dtype=np.float32)
                main_text = text

        reimg, re_box, _, _ = self.get_random_data(self.root_path,
                                                    main_line,
                                                    self.input_shape_reimg,
                                                    random=self.train,
                                                    query=False)
        reimg = np.transpose(preprocess_input(np.array(reimg, dtype=np.float32)), (2, 0, 1))
        re_box, re_mask = self.process_box(re_box)

        main_q_xy, main_q_box, main_text = self.apply_prompt_mode(
            main_q_xy, main_q_box, main_text, index
        )

        q_imgs = torch.from_numpy(np.array(q_imgs)).type(torch.FloatTensor).unsqueeze(0)
        re_imgs = torch.from_numpy(np.expand_dims(np.array(reimg), 0)).type(torch.FloatTensor)
        re_imgs = re_imgs.expand(1, -1, -1, -1)
        q_xys = torch.from_numpy(np.expand_dims(np.array(main_q_xy, dtype=np.float32), 0)).type(torch.FloatTensor)
        q_boxes = torch.from_numpy(np.expand_dims(np.array(main_q_box, dtype=np.float32), 0)).type(torch.FloatTensor)
        re_masks = torch.from_numpy(np.expand_dims(np.array(re_mask), 0)).type(torch.FloatTensor)
        texts = [main_text]
        indexes = [[index, 0]]
        targets = [
            {
                "labels": torch.from_numpy(re_box[:, 4]).type(torch.LongTensor),
                "boxes": torch.from_numpy(re_box[:, :4]).type(torch.FloatTensor)
            }
        ]
        return q_imgs, re_imgs, q_xys, q_boxes, targets, re_masks, texts, queryimg_names, rsimg_names, indexes

    def _build_pair_aware_item(self, pairs, scene_path, index):
        M = len(pairs)
        x = len(pairs[0])

        q_imgs_list = []
        main_q_xys = []
        main_q_boxes = []
        main_texts = []
        queryimg_names_list = []
        re_imgs_list = []
        re_masks_list = []
        targets_list = []
        rsimg_names_list = []
        indexes_list = []

        for m, pair in enumerate(pairs):
            main_line = pair[0]

            pair_q_imgs = []
            pair_q_names = []
            for d, data_line in enumerate(pair):
                q_img, q_xy, q_box, text, queryimg_name, rsimg_name = self.get_random_data(
                    self.root_path, data_line, self.input_shape_qimg,
                    random=False, query=True
                )
                q_img = np.transpose(preprocess_input(np.array(q_img, dtype=np.float32)), (2, 0, 1))
                pair_q_imgs.append(q_img)
                pair_q_names.append(queryimg_name)
                if d == 0:
                    main_q_xys.append(q_xy)
                    main_q_boxes.append(q_box)
                    main_texts.append(text)

            q_imgs_list.append(np.stack(pair_q_imgs, axis=0))
            queryimg_names_list.append(pair_q_names)

        synthetic_annotations = []
        for m in range(M):
            synthetic_annotations.append(pairs[m][0]['annotations'][0])
        synthetic_sat_line = {
            'drone_image_path': pairs[0][0]['drone_image_path'],
            'satellite_image_path': scene_path,
            'annotations': synthetic_annotations,
        }
        sat_img, sat_boxes_all, _, sat_name = self.get_random_data(
            self.root_path, synthetic_sat_line, self.input_shape_reimg,
            random=self.train, query=False
        )
        sat_img_proc = np.transpose(preprocess_input(np.array(sat_img, dtype=np.float32)), (2, 0, 1))

        for m in range(M):
            main_q_xy_m, main_q_box_m, main_text_m = self.apply_prompt_mode(
                np.array(main_q_xys[m], dtype=np.float32),
                np.array(main_q_boxes[m], dtype=np.float32),
                main_texts[m], index
            )
            main_q_xys[m] = main_q_xy_m
            main_q_boxes[m] = main_q_box_m
            main_texts[m] = main_text_m

            sat_box = sat_boxes_all[m]
            sat_box_arr = np.array([sat_box], dtype=np.float32)
            re_box, re_mask = self.process_box(sat_box_arr)

            re_imgs_list.append(sat_img_proc)
            re_masks_list.append(re_mask)
            targets_list.append({
                "labels": torch.from_numpy(re_box[:, 4]).type(torch.LongTensor),
                "boxes": torch.from_numpy(re_box[:, :4]).type(torch.FloatTensor)
            })
            rsimg_names_list.append(sat_name)
            indexes_list.append([index, m])

        q_imgs = torch.from_numpy(np.stack(q_imgs_list, axis=0)).type(torch.FloatTensor)
        re_imgs = torch.from_numpy(np.stack(re_imgs_list, axis=0)).type(torch.FloatTensor)
        q_xys = torch.from_numpy(np.stack([np.array(xy, dtype=np.float32) for xy in main_q_xys], axis=0)).type(torch.FloatTensor)
        q_boxes = torch.from_numpy(np.stack([np.array(bx, dtype=np.float32) for bx in main_q_boxes], axis=0)).type(torch.FloatTensor)
        re_masks = torch.from_numpy(np.stack(re_masks_list, axis=0)).type(torch.FloatTensor)

        return q_imgs, re_imgs, q_xys, q_boxes, targets_list, re_masks, main_texts, queryimg_names_list, rsimg_names_list, indexes_list

    def _normalize_prompt_mode(self, prompt_mode):
        prompt_mode = (prompt_mode or 'all').lower()
        if prompt_mode == 'click':
            return 'point'
        if prompt_mode not in ('point', 'box', 'text', 'all', 'random'):
            raise ValueError(
                "prompt_mode must be one of: point, click, box, text, all, random"
            )
        return prompt_mode

    def _selected_prompts(self, index):
        if self.prompt_mode == 'all':
            return list(self.prompts)
        if self.prompt_mode == 'random':
            if self.train:
                num_prompts = random.randint(1, len(self.prompts))
                return random.sample(self.prompts, k=num_prompts)
            return self.val_prompts_list[index]
        return [self.prompt_mode]

    def apply_prompt_mode(self, q_xy, q_box, text, index):
        selected_prompt = self._selected_prompts(index)
        if 'point' not in selected_prompt:
            q_xy = np.expand_dims(np.array([-1 for _ in range(2)], dtype=np.float32), 0)
        if 'box' not in selected_prompt:
            q_box = np.expand_dims(np.array([-1 for _ in range(4)], dtype=np.float32), 0)
        if 'text' not in selected_prompt:
            text = ''
        return q_xy, q_box, text

    def process_box(self, box):
        box = np.array(box, dtype=np.float32)
        xyxy_box = np.zeros((len(box), 5))
        if len(box) != 0:
            xyxy_box[:, 0] = box[:, 0] - box[:, 2] / 2
            xyxy_box[:, 1] = box[:, 1] - box[:, 3] / 2
            xyxy_box[:, 2] = box[:, 0] + box[:, 2] / 2
            xyxy_box[:, 3] = box[:, 1] + box[:, 3] / 2

        mask = np.zeros((1, self.input_shape_reimg[1], self.input_shape_reimg[0]))

        for single_box in xyxy_box:
            mask[0, int(single_box[1]):int(single_box[3]), int(single_box[0]):int(single_box[2])] = 1

        if len(box) != 0:
            xyxy_box[:, [0, 2]] = xyxy_box[:, [0, 2]] / self.input_shape_reimg[0]
            xyxy_box[:, [1, 3]] = xyxy_box[:, [1, 3]] / self.input_shape_reimg[1]
            xyxy_box[:, 2:4] = xyxy_box[:, 2:4] - xyxy_box[:, 0:2]
            xyxy_box[:, 0:2] = xyxy_box[:, 0:2] + xyxy_box[:, 2:4] / 2
            xyxy_box[:, 4] = 0
        else:
            xyxy_box = np.zeros([0, 5], np.float32)
            xyxy_box[:, 4] = 1

        return np.array(xyxy_box, dtype=np.float32), mask

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, root_path, data_line, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.4, random=True,
                        query=True):
        queryimg_name, rsimg_name, annotations = data_line['drone_image_path'], data_line['satellite_image_path'], \
        data_line['annotations']
        if query:
            image = Image.open(root_path + queryimg_name)
            image = cvtColor(image)
            iw, ih = image.size
            h, w = input_shape
            if not random:
                scale = min(w / iw, h / ih)
                nw = int(iw * scale)
                nh = int(ih * scale)
                dx = (w - nw) // 2
                dy = (h - nh) // 2

                image = image.resize((nw, nh), Image.BICUBIC)
                new_image = Image.new('RGB', (w, h), (128, 128, 128))
                new_image.paste(image, (dx, dy))
                image_data = np.array(new_image, np.float32)

                drone_boxes = []
                drone_points = []
                if len(annotations) > 0:
                    for ann in annotations:
                        drone_box = list(ann['drone_box'])
                        drone_point = list(ann['drone_point'])

                        if len(drone_box) > 0 and len(drone_point) > 0:
                            drone_point[0] = drone_point[0] * nw + dx
                            drone_point[1] = drone_point[1] * nh + dy
                            if drone_point[0] < 0:
                                drone_point[0] = 0
                            if drone_point[1] < 0:
                                drone_point[1] = 0
                            if drone_point[0] > w:
                                drone_point[0] = w
                            if drone_point[1] > h:
                                drone_point[1] = h
                            drone_point[0] = drone_point[0] / w
                            drone_point[1] = drone_point[1] / h

                            drone_box[0] = drone_box[0] * nw + dx
                            drone_box[1] = drone_box[1] * nh + dy
                            drone_box[0] = max(drone_box[0], 0)
                            drone_box[1] = max(drone_box[1], 0)
                            drone_box[2] = min(drone_box[2] * nw, w) / w
                            drone_box[3] = min(drone_box[3] * nh, h) / h
                            drone_box[0] = drone_box[0] / w
                            drone_box[1] = drone_box[1] / h

                            drone_boxes.append(drone_box)
                            drone_points.append(drone_point)

                if len(drone_boxes) == 0:
                    drone_boxes.append([0 for _ in range(4)])
                if len(drone_points) == 0:
                    drone_points.append([0 for _ in range(2)])

                assert len(drone_boxes) == len(drone_points), print(drone_points, drone_boxes)
                assert len(drone_boxes) > 0, print('drone_boxes:', annotations)
                assert len(drone_points) > 0, print('drone_points:', annotations)

                text = ann['drone_sentence']
                return image_data, drone_points, drone_boxes, text, queryimg_name, rsimg_name
        else:
            image = Image.open(root_path + rsimg_name)
            image = cvtColor(image)
            iw, ih = image.size
            h, w = input_shape

            if not random:
                scale = min(w / iw, h / ih)
                nw = int(iw * scale)
                nh = int(ih * scale)
                dx = (w - nw) // 2
                dy = (h - nh) // 2

                image = image.resize((nw, nh), Image.BICUBIC)
                new_image = Image.new('RGB', (w, h), (128, 128, 128))
                new_image.paste(image, (dx, dy))
                image_data = np.array(new_image, np.float32)

                satellite_boxes = []
                if len(annotations) > 0:
                    for ann in annotations:
                        satellite_box = list(ann['satellite_box'])
                        if len(satellite_box) > 0:
                            satellite_box[0] = satellite_box[0] * nw + dx
                            satellite_box[1] = satellite_box[1] * nh + dy
                            satellite_box[0] = max(satellite_box[0], 0)
                            satellite_box[1] = max(satellite_box[1], 0)
                            satellite_box[2] = min(satellite_box[2] * nw, w)
                            satellite_box[3] = min(satellite_box[3] * nh, h)
                            satellite_boxes.append(satellite_box)

                    return image_data, satellite_boxes, queryimg_name, rsimg_name

            new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
            scale = self.rand(.25, 2)
            if new_ar < 1:
                nh = int(scale * h)
                nw = int(nh * new_ar)
            else:
                nw = int(scale * w)
                nh = int(nw / new_ar)
            image = image.resize((nw, nh), Image.BICUBIC)

            dx = int(self.rand(0, w - nw))
            dy = int(self.rand(0, h - nh))
            new_image = Image.new('RGB', (w, h), (128, 128, 128))
            new_image.paste(image, (dx, dy))
            image = new_image

            flip = self.rand() < .5
            if flip: image = image.transpose(Image.FLIP_LEFT_RIGHT)

            image_data = np.array(image, np.uint8)

            r = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1

            hue, sat, val = cv2.split(cv2.cvtColor(image_data, cv2.COLOR_RGB2HSV))
            dtype = image_data.dtype

            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

            image_data = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            image_data = cv2.cvtColor(image_data, cv2.COLOR_HSV2RGB)

            satellite_boxes = []
            if len(annotations) > 0:
                for ann in annotations:
                    satellite_box = list(ann['satellite_box'])
                    if len(satellite_box) > 0:
                        satellite_box[0] = satellite_box[0] * nw + dx
                        satellite_box[1] = satellite_box[1] * nh + dy
                        if flip: satellite_box[0] = w - satellite_box[0]
                        satellite_box[0] = max(satellite_box[0], 0)
                        satellite_box[1] = max(satellite_box[1], 0)
                        satellite_box[2] = min(satellite_box[2] * nw, w)
                        satellite_box[3] = min(satellite_box[3] * nh, h)
                        satellite_boxes.append(satellite_box)

            return image_data, satellite_boxes, queryimg_name, rsimg_name


def LAM_dataset_collate_Scence(batch):
    q_imgs, re_imgs, q_xys, q_boxes, targets, re_masks, texts, queryimg_names, rsimg_names, indexes = batch[0]
    return q_imgs, re_imgs, q_xys, q_boxes, targets, re_masks, texts, queryimg_names, rsimg_names, indexes
