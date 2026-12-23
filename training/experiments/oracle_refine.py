"""Frozen-localizer image caching and candidate viewpoint scoring."""

import os
import sys
import argparse
import pickle
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "log" / "matplotlib"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

from LAM.LAM import LAM
from utils.utils import cvtColor, preprocess_input
from utils.utils_bbox import DecodeBox
from LAM.tools.ops import box_cxcywh_to_xyxy, nested_tensor_from_tensor_list


def load_and_preprocess(image_path, input_shape, data_root):
    full_path = os.path.join(data_root, image_path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Image not found: {full_path}")
    image = Image.open(full_path)
    image = cvtColor(image)
    iw, ih = image.size
    h, w = input_shape
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    image = image.resize((nw, nh), Image.BICUBIC)
    new_image = Image.new('RGB', (w, h), (128, 128, 128))
    new_image.paste(image, (dx, dy))
    image_data = np.array(new_image, dtype=np.float32)
    image_data = np.transpose(preprocess_input(image_data), (2, 0, 1))
    return torch.from_numpy(image_data).type(torch.FloatTensor)


def compute_iou(pred_box_xyxy_pixels, gt_box_norm_cxcywh, input_shape):
    pred = pred_box_xyxy_pixels.clone().float()
    gt = gt_box_norm_cxcywh.clone().float()
    gt[:, [0, 2]] = gt[:, [0, 2]] * input_shape[1]
    gt[:, [1, 3]] = gt[:, [1, 3]] * input_shape[0]
    gt_xyxy = box_cxcywh_to_xyxy(gt)
    x1 = torch.max(pred[:, 0], gt_xyxy[:, 0])
    y1 = torch.max(pred[:, 1], gt_xyxy[:, 1])
    x2 = torch.min(pred[:, 2], gt_xyxy[:, 2])
    y2 = torch.min(pred[:, 3], gt_xyxy[:, 3])
    inter = torch.clamp(x2 - x1, 0) * torch.clamp(y2 - y1, 0)
    area_pred = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_gt = (gt_xyxy[:, 2] - gt_xyxy[:, 0]) * (gt_xyxy[:, 3] - gt_xyxy[:, 1])
    iou = inter / (area_pred + area_gt - inter + 1e-16)
    return iou.item()


def group_by_satellite(data_lines):
    groups = defaultdict(list)
    for line in data_lines:
        sat_key = line['satellite_image_path']
        groups[sat_key].append(line)
    return groups


# ---------------------------------------------------------------------------
# 特征缓存
# ---------------------------------------------------------------------------

def cache_scenario_features(model, samples, input_shape, data_root, device):
    img_cache = {}
    prompt_cache = {}
    sat_cache = None

    drone_paths = set()
    for sample in samples:
        drone_paths.add(sample['drone_image_path'])

    sat_path = samples[0]['satellite_image_path']
    print(f"  Caching features: {len(drone_paths)} UAV views + 1 satellite...")

    # 卫星图
    re_img = load_and_preprocess(sat_path, input_shape, data_root).unsqueeze(0).to(device)
    re_nt = nested_tensor_from_tensor_list([re_img.squeeze(0)])
    refeatures, repos, retoken = model.image_encoder(re_nt)
    resrc, remask = refeatures[-1].decompose()
    sat_cache = {
        'proj_src': model.input_proj(resrc).detach(),
        'qmask': remask.detach(),
        'qpos': repos[-1].detach(),
    }
    del re_img, refeatures, repos, retoken

    # UAV 图
    for drone_path in tqdm(sorted(drone_paths), desc="  UAV features", leave=False):
        q_img = load_and_preprocess(drone_path, input_shape, data_root).unsqueeze(0).to(device)
        q_nt = nested_tensor_from_tensor_list([q_img.squeeze(0)])
        qfeatures, qpos, qtoken = model.image_encoder(q_nt)
        qsrc, qmask = qfeatures[-1].decompose()
        img_cache[drone_path] = {
            'proj_src': model.input_proj(qsrc).detach(),
            'qmask': qmask.detach(),
            'qpos': qpos[-1].detach(),
        }
        del q_img, qfeatures, qpos, qtoken

    # Prompt embeddings
    for sample in samples:
        drone_path = sample['drone_image_path']
        for ann_idx, ann in enumerate(sample['annotations']):
            q_xy = np.array(ann['drone_point'], dtype=np.float32)
            q_box = np.array(ann['drone_box'], dtype=np.float32)
            text = ann.get('drone_sentence', '') or ''
            if len(q_xy) == 0 or q_xy[0] < 0:
                q_xy = np.array([-1, -1], dtype=np.float32)
            if len(q_box) == 0 or q_box[0] < 0:
                q_box = np.array([-1, -1, -1, -1], dtype=np.float32)
            if not text or not isinstance(text, str):
                text = ''

            q_xy_t = torch.from_numpy(q_xy.reshape(1, 1, 2)).type(torch.FloatTensor).to(device)
            q_box_t = torch.from_numpy(q_box.reshape(1, 1, 4)).type(torch.FloatTensor).to(device)
            text_emb = model.language_encoder([text])
            prompt_emb = model.prompt_encoder(text_emb, q_xy_t, q_box_t)
            prompt_emb = F.normalize(prompt_emb, dim=-1)

            # Policy manifests attach a v3 ID for every original numpy-row
            # annotation.  Older exploratory Oracle callers retain their
            # local tuple key, but must not be used for policy manifests.
            target_ids = sample.get('_target_ids')
            cache_key = target_ids[ann_idx] if target_ids is not None else (drone_path, ann_idx)
            prompt_cache[cache_key] = {
                'prompt': prompt_emb.detach(),
                'q_xy_t': q_xy_t,
                'q_box_t': q_box_t,
                'drone_path': drone_path,
            }

    return img_cache, prompt_cache, sat_cache


# ---------------------------------------------------------------------------
# Decode & IoU helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def decode_bbox_from_hs(model, hs, device, decode_box, input_shape_tensor):
    """从 decoder 输出解码 bbox，返回 (bbox_xyxy, confidence) 或 (None, 0)"""
    outputs_class = model.class_embed(hs)
    outputs_coord = model.bbox_embed(hs).sigmoid()
    out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}

    prob = F.softmax(outputs_class[-1], -1)
    conf = prob[..., :-1].max(-1)[0].mean().item()

    decoded_list = decode_box(out, input_shape_tensor)
    if len(decoded_list) == 0 or len(decoded_list[0]) == 0:
        return None, conf
    decoded = torch.cat([d for d in decoded_list])
    confidence = decoded[:, 4]
    max_loc = torch.argwhere(confidence == confidence.max())
    return decoded[max_loc[0][0], :4].unsqueeze(0), conf


def refine_query_step(model, step, proj, qmask, query, qpos):
    return model.transform_query(proj, qmask, query, qpos)[0][-1]


@torch.no_grad()
def batch_decode_queries(model, queries, sat_cache, device, decode_box, input_shape_tensor):
    batch_size = queries.shape[0]
    sat_src = sat_cache['proj_src'].expand(batch_size, -1, -1, -1).contiguous()
    sat_mask = sat_cache['qmask'].expand(batch_size, -1, -1).contiguous()
    sat_pos = sat_cache['qpos'].expand(batch_size, -1, -1, -1).contiguous()

    hs = model.transformer(sat_src, sat_mask, queries, sat_pos)[0]
    outputs_class = model.class_embed(hs)
    outputs_coord = model.bbox_embed(hs).sigmoid()
    out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}

    target_sizes = input_shape_tensor.expand(batch_size, -1)
    decoded_list = decode_box(out, target_sizes)
    probs = F.softmax(outputs_class[-1], -1)
    confs = probs[..., :-1].max(-1)[0].mean(dim=1).detach().cpu().tolist()

    decoded = []
    for item_idx, decoded_item in enumerate(decoded_list):
        if len(decoded_item) == 0:
            decoded.append((None, confs[item_idx]))
            continue
        confidence = decoded_item[:, 4]
        max_loc = torch.argwhere(confidence == confidence.max())
        decoded.append((decoded_item[max_loc[0][0], :4].unsqueeze(0), confs[item_idx]))
    return decoded


@torch.no_grad()
def score_candidate_batch(model, img_cache, candidate_paths, base_query, step,
                          sat_cache, gt_box_t, input_shape, device, decode_box,
                          input_shape_tensor, iou_reference):
    if len(candidate_paths) == 0:
        return []

    proj = torch.cat([img_cache[path]['proj_src'] for path in candidate_paths], dim=0)
    qmask = torch.cat([img_cache[path]['qmask'] for path in candidate_paths], dim=0)
    qpos = torch.cat([img_cache[path]['qpos'] for path in candidate_paths], dim=0)
    query = base_query.expand(len(candidate_paths), -1, -1).contiguous()

    refined_queries = refine_query_step(model, step, proj, qmask, query, qpos)
    decoded = batch_decode_queries(model, refined_queries, sat_cache, device, decode_box, input_shape_tensor)

    results = []
    for cand_path, query_item, (bbox, conf) in zip(candidate_paths, refined_queries, decoded):
        if bbox is None:
            continue
        iou = compute_iou(bbox, gt_box_t, input_shape)
        results.append({
            'candidate': cand_path,
            'iou': iou,
            'gain': iou - iou_reference,
            'bbox': bbox,
            'conf': conf,
            'query': query_item.unsqueeze(0),
        })
    return results


@torch.no_grad()
def single_view_predict(model, img_cache, prompt_cache, cache_key, sat_cache,
                        device, decode_box, input_shape_tensor):
    """单视角预测，返回 (bbox, conf, enhanced_query)"""
    drone_path = prompt_cache[cache_key].get('drone_path', cache_key[0])
    proj = img_cache[drone_path]['proj_src']
    qmask = img_cache[drone_path]['qmask']
    qpos = img_cache[drone_path]['qpos']
    prompt = prompt_cache[cache_key]['prompt']

    T1 = refine_query_step(model, 0, proj, qmask, prompt, qpos)
    enhanced = T1.unsqueeze(0)
    hs = model.transformer(sat_cache['proj_src'], sat_cache['qmask'],
                           T1, sat_cache['qpos'])[0]
    bbox, conf = decode_bbox_from_hs(model, hs, device, decode_box, input_shape_tensor)
    return bbox, conf, enhanced
