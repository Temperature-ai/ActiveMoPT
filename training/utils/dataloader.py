import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset
import random
from utils.utils import cvtColor, preprocess_input
from utils.prompt_schedule import validation_prompt_schedule


class LAMDataset(Dataset):
    def __init__(self, root_path, data_lines, input_shape_reimg, input_shape_qimg, num_classes, train,
                 random_prompts, prompt_mode='all'):
        super(LAMDataset, self).__init__()
        self.data_lines = data_lines
        self.input_shape_reimg = input_shape_reimg
        self.input_shape_qimg = input_shape_qimg
        self.num_classes = num_classes
        self.length = len(self.data_lines)
        self.train = train
        self.root_path = root_path
        self.prompt_mode = self._normalize_prompt_mode(prompt_mode)
        self.random_prompts = random_prompts or self.prompt_mode == 'random'
        self.prompts = ['point', 'box', 'text']
        if self.random_prompts and not self.train:
            self.val_prompts_list = validation_prompt_schedule(self.length)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        index = index % self.length

        reimg, re_box, queryimg_name, rsimg_name = self.get_random_data(self.root_path, self.data_lines[index],
                                                                        self.input_shape_reimg, random=self.train,
                                                                        query=False)
        q_img, q_xy, q_box, text, queryimg_name, rsimg_name = self.get_random_data(self.root_path,
                                                                                   self.data_lines[index],
                                                                                   self.input_shape_qimg, random=False,
                                                                                   query=True)

        reimg = np.transpose(preprocess_input(np.array(reimg, dtype=np.float32)), (2, 0, 1))
        q_img = np.transpose(preprocess_input(np.array(q_img, dtype=np.float32)), (2, 0, 1))
        q_xy = np.array(q_xy, dtype=np.float32)
        q_box = np.array(q_box, dtype=np.float32)

        re_box, re_mask = self.process_box(re_box)

        q_xy, q_box, text = self.apply_prompt_mode(q_xy, q_box, text, index)

        return q_img, reimg, q_xy, q_box, re_box, re_mask, text, queryimg_name, rsimg_name, index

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


def LAM_dataset_collate(batch):
    q_imgs = []
    re_imgs = []
    q_xys = []
    q_boxes = []
    re_boxes = []
    re_masks = []
    texts = []
    indexes = []
    queryimg_names, rsimg_names = [], []
    for q_img, reimg, q_xy, q_box, re_box, re_mask, text, queryimg_name, rsimg_name, index in batch:
        q_imgs.append(q_img)
        re_imgs.append(reimg)
        q_xys.append(q_xy)
        q_boxes.append(q_box)
        re_boxes.append(re_box)
        re_masks.append(re_mask)
        texts.append(text)
        queryimg_names.append(queryimg_name)
        rsimg_names.append(rsimg_name)
        indexes.append(index)
    q_imgs = torch.from_numpy(np.array(q_imgs)).type(torch.FloatTensor)
    re_imgs = torch.from_numpy(np.array(re_imgs)).type(torch.FloatTensor)
    q_xys = torch.from_numpy(np.array(q_xys)).type(torch.FloatTensor)
    q_boxes = torch.from_numpy(np.array(q_boxes)).type(torch.FloatTensor)
    re_masks = torch.from_numpy(np.array(re_masks)).type(torch.FloatTensor)
    targets = [
        {
            "labels": torch.from_numpy(ann[:, 4]).type(torch.LongTensor),
            "boxes": torch.from_numpy(ann[:, :4]).type(torch.FloatTensor)
        } for ann in re_boxes
    ]

    return q_imgs, re_imgs, q_xys, q_boxes, targets, re_masks, texts, queryimg_names, rsimg_names, indexes
