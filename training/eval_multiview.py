"""
Evaluate ActiveMoPT with fixed and random multi-view inputs.

Report fixed 1/2/3/4-view and random 1-4-view metrics using LAM.forward_mv.
"""

import argparse
import json
import os
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from LAM.LAM import LAM
from LAM.tools.ops import box_cxcywh_to_xyxy
from LAM.tools.ops import nested_tensor_from_tensor_list
from utils.dataloader import LAM_dataset_collate
from utils.eval_permutation import (
    index_eval_view_plan,
    load_or_create_eval_view_plan,
    select_eval_views,
)
from utils.utils import cvtColor, preprocess_input, worker_init_fn
from utils.utils_bbox import DecodeBox


PROJECT_ROOT = Path(__file__).resolve().parent


def normalize_root(path):
    return path if path.endswith(os.sep) else path + os.sep


def group_by_satellite(data_lines):
    groups = defaultdict(list)
    for line in data_lines:
        groups[line["satellite_image_path"]].append(line)
    return groups


def load_letterboxed_image(root, image_path, input_shape):
    image = Image.open(os.path.join(root, image_path))
    image = cvtColor(image)
    iw, ih = image.size
    h, w = input_shape
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    image = image.resize((nw, nh), Image.BICUBIC)
    new_image = Image.new("RGB", (w, h), (128, 128, 128))
    new_image.paste(image, (dx, dy))
    image_data = np.array(new_image, dtype=np.float32)
    image_data = np.transpose(preprocess_input(image_data), (2, 0, 1))
    return image_data


def scale_box(root, image_path, box, input_shape):
    image = Image.open(os.path.join(root, image_path))
    iw, ih = image.size
    h, w = input_shape
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    box = list(box)
    return [
        (box[0] * nw + dx) / w,
        (box[1] * nh + dy) / h,
        box[2] * nw / w,
        box[3] * nh / h,
    ]


def scale_point(root, image_path, point, input_shape):
    image = Image.open(os.path.join(root, image_path))
    iw, ih = image.size
    h, w = input_shape
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    point = list(point)
    return [(point[0] * nw + dx) / w, (point[1] * nh + dy) / h]


def build_eval_item(root, line, ann, view_paths, input_shape_reimg, input_shape_qimg):
    q_imgs = [load_letterboxed_image(root, path, input_shape_qimg) for path in view_paths]
    re_img = load_letterboxed_image(root, line["satellite_image_path"], input_shape_reimg)

    q_xy = scale_point(root, line["drone_image_path"], ann["drone_point"], input_shape_qimg)
    q_box = scale_box(root, line["drone_image_path"], ann["drone_box"], input_shape_qimg)
    re_box = scale_box(root, line["satellite_image_path"], ann["satellite_box"], input_shape_reimg)

    q_imgs = np.array(q_imgs, dtype=np.float32)
    re_img = np.expand_dims(np.array(re_img, dtype=np.float32), axis=0)
    q_xy = np.expand_dims(np.array(q_xy, dtype=np.float32), axis=0)
    q_box = np.expand_dims(np.array(q_box, dtype=np.float32), axis=0)
    re_box = np.array([[re_box[0], re_box[1], re_box[2], re_box[3], 0]], dtype=np.float32)
    re_mask = np.zeros((1, input_shape_reimg[1], input_shape_reimg[0]), dtype=np.float32)
    text = ann.get("drone_sentence", "") or ""

    return (
        q_imgs,
        re_img,
        q_xy,
        q_box,
        re_box,
        re_mask,
        text,
        line["drone_image_path"],
        line["satellite_image_path"],
        0,
    )


def make_loader(item, seed, workers):
    return DataLoader(
        [item],
        shuffle=False,
        batch_size=1,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=LAM_dataset_collate,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, rank=0, seed=seed),
    )


def compute_iou(pred_box, gt_box):
    x1 = torch.max(pred_box[:, 0], gt_box[:, 0])
    y1 = torch.max(pred_box[:, 1], gt_box[:, 1])
    x2 = torch.min(pred_box[:, 2], gt_box[:, 2])
    y2 = torch.min(pred_box[:, 3], gt_box[:, 3])
    inter = torch.clamp(x2 - x1, 0) * torch.clamp(y2 - y1, 0)
    area_pred = (pred_box[:, 2] - pred_box[:, 0]) * (pred_box[:, 3] - pred_box[:, 1])
    area_gt = (gt_box[:, 2] - gt_box[:, 0]) * (gt_box[:, 3] - gt_box[:, 1])
    return inter / (area_pred + area_gt - inter + 1e-16)


def empty_metrics():
    return {"total": 0, "skipped": 0, "acc25": 0, "acc50": 0, "ious": []}


def update_metrics(metrics, iou):
    metrics["total"] += 1
    metrics["ious"].append(iou)
    if iou > 0.25:
        metrics["acc25"] += 1
    if iou > 0.5:
        metrics["acc50"] += 1


def evaluate_item(model, item, args, device, decode_box, input_shape_tensor):
    loader = make_loader(item, args.seed, args.workers)
    batch = next(iter(loader))
    q_img, re_img, q_xys, q_boxes = batch[0], batch[1], batch[2], batch[3]
    targets = batch[4]
    texts = batch[6]

    with torch.no_grad():
        q_img = q_img.to(device)
        re_img = re_img.squeeze(0).to(device)
        q_xys = q_xys.to(device)
        q_boxes = q_boxes.to(device)
        targets = [{key: ann[key].to(device) for key in ann} for ann in targets]

        outputs = model.forward_mv(q_img, re_img, q_xys, q_boxes, texts)
        decoded_list = decode_box(outputs, input_shape_tensor)
        if len(decoded_list) == 0:
            return 0.0
        decoded = torch.cat([out for out in decoded_list])
        if len(decoded) == 0:
            return 0.0

        confidence = decoded[:, 4]
        result = decoded[torch.argwhere(confidence == confidence.max())[0][0], :4].unsqueeze(0)

        gt_bbox = targets[0]["boxes"].clone()
        gt_bbox[:, [0, 2]] = gt_bbox[:, [0, 2]] * args.re_imgsz
        gt_bbox[:, [1, 3]] = gt_bbox[:, [1, 3]] * args.re_imgsz
        gt_bbox = box_cxcywh_to_xyxy(gt_bbox)
        return compute_iou(result, gt_bbox).item()


class CachedMultiviewEvaluator:
    def __init__(
        self,
        model,
        root,
        input_shape_reimg,
        input_shape_qimg,
        device,
        decode_box,
        input_shape_tensor,
        eval_batch_size=4,
        cache_device="cpu",
        amp=False,
        amp_dtype="float16",
    ):
        self.model = model
        self.root = root
        self.input_shape_reimg = input_shape_reimg
        self.input_shape_qimg = input_shape_qimg
        self.device = device
        self.decode_box = decode_box
        self.input_shape_tensor = input_shape_tensor
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.cache_device = torch.device("cuda" if cache_device == "cuda" and device.type == "cuda" else "cpu")
        self.amp = bool(amp)
        self.amp_dtype = torch.float16 if amp_dtype == "float16" else torch.bfloat16
        self.image_feature_cache = {}

    def _autocast(self):
        if not self.amp:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _image_feature(self, image_path, input_shape):
        key = (image_path, tuple(input_shape))
        if key not in self.image_feature_cache:
            image = load_letterboxed_image(self.root, image_path, input_shape)
            image = torch.from_numpy(image).type(torch.FloatTensor).to(self.device)
            nested = nested_tensor_from_tensor_list([image])
            with self._autocast():
                features, pos, token = self.model.image_encoder(nested)
                src, mask = features[-1].decompose()
                projected_src = self.model.input_proj(src)
            self.image_feature_cache[key] = {
                "projected_src": projected_src.detach().to(self.cache_device),
                "mask": mask.detach().to(self.cache_device),
                "pos": pos[-1].detach().to(self.cache_device),
            }
        cached = self.image_feature_cache[key]
        return {
            "projected_src": cached["projected_src"].to(self.device),
            "mask": cached["mask"].to(self.device),
            "pos": cached["pos"].to(self.device),
        }

    def _prompt(self, line, ann):
        q_xy = scale_point(self.root, line["drone_image_path"], ann["drone_point"], self.input_shape_qimg)
        q_box = scale_box(self.root, line["drone_image_path"], ann["drone_box"], self.input_shape_qimg)
        q_xy = torch.from_numpy(np.array(q_xy, dtype=np.float32).reshape(1, 1, 2)).to(self.device)
        q_box = torch.from_numpy(np.array(q_box, dtype=np.float32).reshape(1, 1, 4)).to(self.device)
        text = ann.get("drone_sentence", "") or ""
        text_embedding = self.model.language_encoder([text])
        prompt = self.model.prompt_encoder(text_embedding, q_xy, q_box)
        return F.normalize(prompt, dim=-1)

    def compute_prefix_queries(self, line, ann, view_paths, max_views):
        query = self._prompt(line, ann)
        queries = {}

        first_feature = self._image_feature(view_paths[0], self.input_shape_qimg)
        with self._autocast():
            query = self.model.transform_query(
                first_feature["projected_src"],
                first_feature["mask"],
                query,
                first_feature["pos"],
            )[0][-1]
        queries[1] = query

        for view_idx, view_path in enumerate(view_paths[1:max_views], start=1):
            feature = self._image_feature(view_path, self.input_shape_qimg)
            with self._autocast():
                query = self.model.transform_new_query(
                    feature["projected_src"],
                    feature["mask"],
                    query,
                    feature["pos"],
                )[0][-1]
            queries[view_idx + 1] = query
        return queries

    def _batched_outputs(self, line, items):
        sat_feature = self._image_feature(line["satellite_image_path"], self.input_shape_reimg)
        query = torch.cat([item["query"] for item in items], dim=0)
        batch_size = query.shape[0]
        sat_src = sat_feature["projected_src"].expand(batch_size, -1, -1, -1).contiguous()
        sat_mask = sat_feature["mask"].expand(batch_size, -1, -1).contiguous()
        sat_pos = sat_feature["pos"].expand(batch_size, -1, -1, -1).contiguous()

        with self._autocast():
            hs = self.model.transformer(
                sat_src,
                sat_mask,
                query,
                sat_pos,
            )[0]
            outputs_class = self.model.class_embed(hs)
            outputs_coord = self.model.bbox_embed(hs).sigmoid()
        outputs = []
        for item_idx, item in enumerate(items):
            outputs.append(
                {
                    "pred_logits": outputs_class[-1, item_idx : item_idx + 1],
                    "pred_boxes": outputs_coord[-1, item_idx : item_idx + 1],
                    "aux_out": [hs[-1, item_idx : item_idx + 1], item["query"]],
                    "mode": item["mode"],
                    "view_count": item["view_count"],
                }
            )
        return outputs

    def _iou_from_outputs(self, line, ann, outputs, re_imgsz):
        decoded_list = self.decode_box(outputs, self.input_shape_tensor)
        if len(decoded_list) == 0:
            return 0.0
        decoded = torch.cat([out for out in decoded_list])
        if len(decoded) == 0:
            return 0.0

        confidence = decoded[:, 4]
        result = decoded[torch.argwhere(confidence == confidence.max())[0][0], :4].unsqueeze(0)

        gt_bbox = scale_box(
            self.root, line["satellite_image_path"], ann["satellite_box"], self.input_shape_reimg
        )
        gt_bbox = torch.from_numpy(np.array(gt_bbox, dtype=np.float32).reshape(1, 4)).to(self.device)
        gt_bbox[:, [0, 2]] = gt_bbox[:, [0, 2]] * re_imgsz
        gt_bbox[:, [1, 3]] = gt_bbox[:, [1, 3]] * re_imgsz
        gt_bbox = box_cxcywh_to_xyxy(gt_bbox)
        return compute_iou(result, gt_bbox).item()

    def _outputs(self, line, ann, view_paths):
        # Compatibility path: view_paths[0] is refined with self.model.transform_query;
        # view_paths[1:] is refined with self.model.transform_new_query in compute_prefix_queries.
        queries = self.compute_prefix_queries(line, ann, view_paths, len(view_paths))
        return self._batched_outputs(
            line,
            [{"mode": "single", "view_count": len(view_paths), "query": queries[len(view_paths)]}],
        )[0]

    def evaluate_prefixes(self, line, ann, mode_to_view_paths, re_imgsz):
        with torch.inference_mode():
            max_views = max(len(view_paths) for view_paths in mode_to_view_paths.values())
            reference_order = max(mode_to_view_paths.values(), key=len)
            queries = self.compute_prefix_queries(line, ann, reference_order, max_views)

            items = []
            view_count_to_modes = defaultdict(list)
            for mode, view_paths in mode_to_view_paths.items():
                view_count = len(view_paths)
                view_count_to_modes[view_count].append(mode)
            for view_count in sorted(view_count_to_modes):
                items.append(
                    {
                        "mode": view_count_to_modes[view_count][0],
                        "view_count": view_count,
                        "query": queries[view_count],
                    }
                )

            iou_by_mode = {}
            for chunk_start in range(0, len(items), self.eval_batch_size):
                chunk = items[chunk_start : chunk_start + self.eval_batch_size]
                for outputs in self._batched_outputs(line, chunk):
                    iou = self._iou_from_outputs(line, ann, outputs, re_imgsz)
                    for mode in view_count_to_modes[outputs["view_count"]]:
                        iou_by_mode[mode] = iou
            return iou_by_mode

    def evaluate(self, line, ann, view_paths, re_imgsz):
        with torch.inference_mode():
            outputs = self._outputs(line, ann, view_paths)
            return self._iou_from_outputs(line, ann, outputs, re_imgsz)
