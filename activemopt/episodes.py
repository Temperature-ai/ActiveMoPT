"""Closed-loop acquisition for one prompted target at a time."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from torchvision.ops import box_convert


@dataclass
class Episode:
    images: dict
    first: int
    satellite: torch.Tensor
    text: str
    point: torch.Tensor = None
    box: torch.Tensor = None

    def __post_init__(self):
        if self.first not in self.images or not self.images.keys() <= set(range(54)):
            raise ValueError("Expected an available initial view and IDs from 0 to 53")

    def candidates(self, history):
        return sorted(self.images.keys() - set(history)) if len(history) < 7 else []

    def inputs(self, history):
        return (
            torch.stack([self.images[i] for i in history])[None],
            self.satellite[None],
            [self.text],
            None if self.point is None else self.point.reshape(1, 1, 2),
            None if self.box is None else self.box.reshape(1, 1, 4),
        )

    def policy_inputs(self, result, history):
        available = torch.zeros(1, 54, dtype=torch.bool, device=self.satellite.device)
        available[:, list(self.images)] = True
        return result, torch.tensor([history], device=available.device), available


def observer(model, episode):
    """Reuse frozen encodings and query prefixes only within this episode."""
    if not hasattr(model, "encode"):
        return lambda history: model(*episode.inputs(history))[1]
    satellite = model.encode(episode.satellite[None])
    point = None if episode.point is None else episode.point.view(1, 1, 2)
    box = None if episode.box is None else episode.box.view(1, 1, 4)
    prompt = F.normalize(
        model.prompt_encoder(model.language_encoder([episode.text]), point, box), dim=-1
    )
    features = {}
    states = {}

    def observe(history):
        for depth in range(1, len(history) + 1):
            prefix = history[:depth]
            if prefix in states:
                continue
            previous = states.get(prefix[:-1])
            view = prefix[-1]
            if view not in features:
                features[view] = model.encode(episode.images[view][None])
            src, mask, pos = features[view]
            update = (
                model.transform_query if previous is None else model.transform_new_query
            )
            query = update(
                src, mask, prompt if previous is None else previous["query"], pos
            )
            result = model.decode(satellite, query)
            result["previous_box"] = (result if previous is None else previous)["box"]
            states[prefix] = result
        return states[history]

    return observe


@torch.no_grad()
def predict(model, episode):
    observe = observer(model, episode)
    history = (episode.first,)
    while True:
        result = observe(history)
        if not episode.candidates(history):
            break
        stop, views = model.policy(*episode.policy_inputs(result, history))
        if stop.item() >= 0:
            break
        history += (views.argmax().item(),)
    return history, result["box"][0]


def episode_iou(boxes, targets):
    """Score paired predictions and targets within the satellite image."""
    pred = box_convert(boxes.float(), "cxcywh", "xyxy").clamp(0, 1)
    truth = box_convert(targets.float(), "cxcywh", "xyxy").clamp(0, 1)
    lo = torch.maximum(pred[..., :2], truth[..., :2])
    hi = torch.minimum(pred[..., 2:], truth[..., 2:])
    intersection = (hi - lo).clamp_min(0).prod(-1)
    pred_area = (pred[..., 2:] - pred[..., :2]).prod(-1)
    truth_area = (truth[..., 2:] - truth[..., :2]).prod(-1)
    return intersection / (pred_area + truth_area - intersection).clamp_min(1e-8)


def quality(result, target):
    box = result["box"]
    overlap = episode_iou(box, target.reshape(1, 4)).item()
    distance = (box[0, :2] - target[:2]).norm().item() / math.sqrt(2)
    return overlap, distance
