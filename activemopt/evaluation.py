"""Closed-loop evaluation. Target boxes are used only after prediction."""

import json
from contextlib import nullcontext

import torch

from .episodes import predict, quality


@torch.no_grad()
def evaluate(model, data, indices, output=None):
    model.eval()
    total = hits25 = hits50 = views = 0
    if not len(indices):
        raise ValueError("Empty evaluation split")
    with output.open("w", encoding="utf8") if output else nullcontext() as stream:
        for index in indices:
            key, episode, target = data[index]
            history, box = predict(model, episode)
            iou, _ = quality({"box": box[None]}, target)
            total += iou
            hits25 += iou >= 0.25
            hits50 += iou >= 0.50
            views += len(history)
            if stream:
                print(
                    json.dumps(
                        dict(
                            id=key,
                            scene=data.samples[index][1],
                            history=history,
                            box=box.tolist(),
                            iou=iou,
                        )
                    ),
                    file=stream,
                )
    n = len(indices)
    return {
        "episodes": n,
        "mIoU": total / n,
        "Acc@0.25": hits25 / n,
        "Acc@0.50": hits50 / n,
        "Avg. Views": views / n,
    }
