import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def metric_from_values(values, metric):
    total = values["total"]
    if total <= 0:
        return None
    if metric == "acc25":
        return values["acc25"] / total
    if metric == "acc50":
        return values["acc50"] / total
    if metric == "miou":
        return float(np.array(values["ious"], dtype=np.float32).mean())
    raise ValueError(f"Unknown eval_best_metric: {metric}")


def score_eval_best(metrics, metric, modes):
    scores = [metric_from_values(metrics[mode], metric) for mode in modes if mode in metrics]
    scores = [score for score in scores if score is not None]
    return float(np.mean(scores)) if scores else None


def apply_freeze_by_adaptor_train_scope(model, train_scope):
    if train_scope not in {"new_query_only", "decoder_head"}:
        raise ValueError(f"Unknown adaptor_train_scope: {train_scope}")

    trainable_prefixes = ("transform_new_query.",)
    if train_scope == "decoder_head":
        trainable_prefixes = (
            "transform_new_query.",
            "transformer.",
            "class_embed.",
            "bbox_embed.",
        )

    total_params = 0
    frozen_params = 0
    trainable_params = 0
    trainable_names = []
    frozen_names = []

    for name, param in model.named_parameters():
        total_params += param.numel()
        if name.startswith(trainable_prefixes):
            param.requires_grad = True
            trainable_params += param.numel()
            trainable_names.append(name)
        else:
            param.requires_grad = False
            frozen_params += param.numel()
            frozen_names.append(name)

    return {
        "total_params": total_params,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
    }


def apply_freeze_image_encoder_only(model):
    total_params = 0
    frozen_params = 0
    trainable_params = 0
    trainable_names = []
    frozen_names = []

    for name, param in model.named_parameters():
        total_params += param.numel()
        if name.startswith("image_encoder."):
            param.requires_grad = False
            frozen_params += param.numel()
            frozen_names.append(name)
        else:
            param.requires_grad = True
            trainable_params += param.numel()
            trainable_names.append(name)

    return {
        "total_params": total_params,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
    }


def apply_freeze_by_train_scope(model, train_scope):
    if train_scope == "image_encoder_frozen":
        return apply_freeze_image_encoder_only(model)
    if train_scope != "t0_singleview":
        raise ValueError(f"Unknown train_scope: {train_scope}")

    total_params = 0
    frozen_params = 0
    trainable_params = 0
    trainable_names = []
    frozen_names = []
    frozen_prefixes = ("image_encoder.", "transform_new_query.")

    for name, param in model.named_parameters():
        total_params += param.numel()
        if name.startswith(frozen_prefixes):
            param.requires_grad = False
            frozen_params += param.numel()
            frozen_names.append(name)
        else:
            param.requires_grad = True
            trainable_params += param.numel()
            trainable_names.append(name)

    return {
        "total_params": total_params,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
    }


def load_matching_weights(model, checkpoint_path, device, init_query_from_transformer=False):
    if checkpoint_path == "":
        return [], [], {
            "loaded_query": False,
            "loaded_new_query": False,
            "query_init_source": "random",
            "new_query_init_source": "random",
            "messages": [],
        }
    model_dict = model.state_dict()
    pretrained_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    load_key, no_load_key, temp_dict = [], [], {}
    for key, value in pretrained_dict.items():
        if key in model_dict.keys() and np.shape(model_dict[key]) == np.shape(value):
            temp_dict[key] = value
            load_key.append(key)
        else:
            no_load_key.append(key)
    model_dict.update(temp_dict)
    model.load_state_dict(model_dict)
    loaded_query = any(key.startswith("transform_query.") for key in load_key)
    loaded_new_query = any(key.startswith("transform_new_query.") for key in load_key)
    loaded_transformer = any(key.startswith("transformer.") for key in load_key)

    messages = []
    query_init_source = "checkpoint" if loaded_query else "random"
    if (
        init_query_from_transformer
        and not loaded_query
        and loaded_transformer
        and hasattr(model, "transformer")
        and hasattr(model, "transform_query")
    ):
        _copy_module_state(model.transformer, model.transform_query)
        query_init_source = "transformer"
        messages.append("transform_query <- transformer")

    new_query_init_source = "checkpoint" if loaded_new_query else "random"
    if not loaded_new_query and hasattr(model, "transform_query") and hasattr(model, "transform_new_query"):
        _copy_module_state(model.transform_query, model.transform_new_query)
        new_query_init_source = "transform_query"
        messages.append("transform_new_query <- transform_query")

    return load_key, no_load_key, {
        "loaded_query": loaded_query,
        "loaded_new_query": loaded_new_query,
        "loaded_transformer": loaded_transformer,
        "query_init_source": query_init_source,
        "new_query_init_source": new_query_init_source,
        "messages": messages,
    }


def _copy_module_state(source_module, target_module):
    target_module.load_state_dict(source_module.state_dict(), strict=True)


def write_loaded_keys(debug_dir, stage, checkpoint_path, load_key, no_load_key, extra=None):
    os.makedirs(debug_dir, exist_ok=True)
    payload = {
        "stage": stage,
        "checkpoint_path": checkpoint_path,
        "successful_key_count": len(load_key),
        "failed_key_count": len(no_load_key),
        "successful_keys": load_key,
        "failed_keys": no_load_key,
    }
    if extra:
        payload.update(extra)
    with open(os.path.join(debug_dir, "loaded_keys.txt"), "w") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_config(save_dir, args, freeze_stats, extra=None):
    os.makedirs(save_dir, exist_ok=True)
    config = {
        "argv": sys.argv,
        "args": vars(args),
        "freeze_stats": {
            key: value
            for key, value in freeze_stats.items()
            if key not in {"trainable_names", "frozen_names"}
        },
        "trainable_names": freeze_stats.get("trainable_names", []),
        "frozen_names": freeze_stats.get("frozen_names", []),
        "start_time": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }
    if extra:
        config.update(extra)
    with open(os.path.join(save_dir, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False, default=str)


def write_command(save_dir):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "command.txt"), "w") as handle:
        handle.write(" ".join([_quote_arg(arg) for arg in sys.argv]) + "\n")


def write_first_batch_shapes(debug_dir, batch, label="multiview batch"):
    os.makedirs(debug_dir, exist_ok=True)
    q_img, re_img, q_xys, q_boxes, targets, re_mask, texts = batch[:7]
    target_shapes = [tuple(target["boxes"].shape) for target in targets]
    view_count = q_img.shape[1] if q_img.dim() == 5 else None
    with open(os.path.join(debug_dir, "first_batch_shapes.txt"), "w") as handle:
        handle.write(f"{label}\n")
        handle.write(f"q_imgs.shape={tuple(q_img.shape)}\n")
        handle.write(f"re_imgs.shape={tuple(re_img.shape)}\n")
        handle.write(f"q_xys.shape={tuple(q_xys.shape)}\n")
        handle.write(f"q_boxes.shape={tuple(q_boxes.shape)}\n")
        handle.write(f"re_masks.shape={tuple(re_mask.shape)}\n")
        handle.write(f"targets.boxes={target_shapes}\n")
        handle.write(f"view_count={view_count}\n")
        handle.write(f"text_count={len(texts)}\n")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _quote_arg(arg):
    if not arg or any(ch.isspace() for ch in arg):
        return repr(arg)
    return arg
