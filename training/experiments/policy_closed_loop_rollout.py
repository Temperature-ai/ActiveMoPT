"""Run policy-controlled multiview localization rollouts on held-out scenes.

Oracle gain labels are deliberately not inputs here.  A policy sees only the
satellite image, prompt, and UAV views it has already selected.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from LAM.LAM import LAM
from experiments.oracle_policy_trajectory_manifest import build_view_index
from eval_multiview import load_letterboxed_image
from utils.policy_training import POLICY_PATH_TRUNK_PREFIXES, two_head_action_predictions
from utils.checkpoint_paths import resolve_base_weights
from utils.training_mv_helpers import load_matching_weights
from utils.policy_manifest import audit_manifest_v3, make_target_id
from utils.eval_prompt import apply_eval_prompt_mode


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a policy checkpoint in closed loop")
    parser.add_argument("--policy_checkpoint", required=True, type=str)
    parser.add_argument("--base_weights", default="", type=str,
                        help="Override the adapted localizer associated with this policy")
    parser.add_argument("--data_root", default="/path/to/", type=str)
    parser.add_argument("--data_file", default="test_MoP.npy", type=str)
    parser.add_argument("--dinov2_path", default=str(PROJECT_ROOT / "assets/models/dinov2-base"), type=str)
    parser.add_argument("--clip_path", default=str(PROJECT_ROOT / "assets/clip/ViT-L-14.pt"), type=str)
    parser.add_argument("--re_imgsz", default=512, type=int)
    parser.add_argument("--q_imgsz", default=512, type=int)
    parser.add_argument("--serial-eval", action="store_true", help="Evaluate one target at a time")
    parser.add_argument("--max_views", default=7, type=int)
    parser.add_argument("--stop_threshold", default=0.5, type=float)
    parser.add_argument(
        "--prompt_mode",
        default="all",
        choices=["all", "point", "box", "text"],
        help="strict evaluation prompt modalities; box removes point coordinates entirely",
    )
    parser.add_argument("--max_scenarios", default=None, type=int)
    parser.add_argument(
        "--scene_ids_file",
        default="",
        type=str,
        help="optional JSON file containing an explicit ordered scene-ID list",
    )
    parser.add_argument(
        "--scene_ids_key",
        default="val_scene_ids",
        type=str,
        help="key inside --scene_ids_file containing the selected scene IDs",
    )
    parser.add_argument("--max_episodes_per_scenario", default=None, type=int)
    parser.add_argument(
        "--candidate_manifest",
        default="",
        type=str,
        help="optional Oracle candidate-gain manifest; used only to report matched-state regret",
    )
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--cuda_memory_fraction", default=0.85, type=float)
    parser.add_argument("--output_dir", required=True, type=str)
    return parser.parse_args()


def normalize_root(path):
    return path if path.endswith(os.sep) else path + os.sep


def group_by_satellite(data_lines):
    groups = defaultdict(list)
    for line in data_lines:
        groups[line["satellite_image_path"]].append(line)
    return groups


def box_iou_cxcywh(prediction, target):
    """IoU for normalized [cx, cy, w, h] boxes without torchvision."""
    pred = prediction.float()
    target = target.float()
    pred_xyxy = torch.stack(
        [
            pred[..., 0] - pred[..., 2] / 2,
            pred[..., 1] - pred[..., 3] / 2,
            pred[..., 0] + pred[..., 2] / 2,
            pred[..., 1] + pred[..., 3] / 2,
        ],
        dim=-1,
    ).clamp(0, 1)
    target_xyxy = torch.stack(
        [
            target[..., 0] - target[..., 2] / 2,
            target[..., 1] - target[..., 3] / 2,
            target[..., 0] + target[..., 2] / 2,
            target[..., 1] + target[..., 3] / 2,
        ],
        dim=-1,
    ).clamp(0, 1)
    top_left = torch.maximum(pred_xyxy[..., :2], target_xyxy[..., :2])
    bottom_right = torch.minimum(pred_xyxy[..., 2:], target_xyxy[..., 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)
    pred_area = (pred_xyxy[..., 2:] - pred_xyxy[..., :2]).prod(dim=-1)
    target_area = (target_xyxy[..., 2:] - target_xyxy[..., :2]).prod(dim=-1)
    return intersection / (pred_area + target_area - intersection).clamp(min=1e-8)


def load_policy_model(args, device):
    payload = torch.load(args.policy_checkpoint, map_location=device, weights_only=False)
    if "policy_state_dict" not in payload:
        raise ValueError("--policy_checkpoint must be a lightweight policy delta checkpoint")
    if payload.get("policy_arch") != "two_head":
        raise ValueError("closed-loop evaluator currently requires a two-head policy checkpoint")
    payload["base_weights"] = resolve_base_weights(
        args.policy_checkpoint, payload.get("base_weights"), args.base_weights
    )
    model = LAM(
        "dino", "sine", 256, 256, 1, 100,
        [args.q_imgsz, args.q_imgsz], device, False, False, False,
        dinov2_path=args.dinov2_path,
        clip_path=args.clip_path,
        policy_state_encoder=payload.get("policy_state_encoder", "legacy_sum"),
        policy_context_features=payload.get("policy_context_features", "none"),
        policy_adapter_dropout=payload.get("policy_adapter_dropout", 0.1),
        policy_detach_localization=payload.get("policy_detach_localization", True),
        policy_state_ablation=payload.get("policy_state_ablation", "full"),
    )
    load_matching_weights(model, payload["base_weights"], device, init_query_from_transformer=True)
    missing, unexpected = model.load_state_dict(payload["policy_state_dict"], strict=False)
    unexpected = [
        key for key in unexpected
        if not key.startswith(("policy_", *POLICY_PATH_TRUNK_PREFIXES))
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected non-policy checkpoint keys: {unexpected}")
    model.to(device).eval()
    model.freeze_bn()
    return model, payload


def load_candidate_gains(manifest_path, source_data_path=None):
    """Index dense Oracle gains by the exact policy state they describe."""
    if not manifest_path:
        return {}
    import pickle

    manifest_path = Path(manifest_path)
    with open(manifest_path, "rb") as handle:
        manifest = pickle.load(handle)
    audit_manifest_v3(manifest, manifest_path, data_path=source_data_path)
    gain_file = manifest["metadata"].get("candidate_gain_file")
    if not gain_file:
        raise ValueError("Candidate manifest has no candidate_gain_file metadata")
    gains = np.load(manifest_path.parent / gain_file)["gain"]
    samples = manifest["policy_samples"]
    if gains.shape[0] != len(samples):
        raise ValueError("Candidate gains do not align with policy_samples")
    index = {}
    for row, sample in enumerate(samples):
        candidate_row = int(sample.get("candidate_target_index", row))
        if not 0 <= candidate_row < gains.shape[0]:
            raise ValueError(f"Invalid candidate_target_index {candidate_row} at policy row {row}")
        key = (sample["target_id"], tuple(int(value) for value in sample["state_view_ids"]))
        if key in index:
            raise ValueError(f"Duplicate candidate state in v3 manifest: {key}")
        index[key] = gains[candidate_row]
    return index


def matched_candidate_regret(candidate_gains, available, visited, action, terminal):
    if candidate_gains is None:
        return None
    valid = (available > 0) & (visited == 0) & np.isfinite(candidate_gains)
    if not valid.any():
        return None
    best_gain = float(candidate_gains[valid].max())
    chosen_gain = 0.0 if terminal else float(candidate_gains[action])
    if not np.isfinite(chosen_gain):
        return None
    return {"best_candidate_gain": best_gain, "chosen_candidate_gain": chosen_gain, "candidate_regret": best_gain - chosen_gain}


def run_episode(model, root, satellite, line, annotation_index, source_row_index, target_id, view_index, args, device, candidate_index=None, step_handle=None, image_loader=None):
    image_loader = image_loader or load_letterboxed_image
    annotation = line["annotations"][annotation_index]
    state_paths = [line["drone_image_path"]]
    state_ids = [view_index["path_to_id"][state_paths[0]]]
    available = torch.tensor(view_index["available_mask"], dtype=torch.float32, device=device)[None]
    satellite_image = torch.from_numpy(
        image_loader(root, satellite, [args.re_imgsz, args.re_imgsz])
    ).float()[None].to(device)
    q_xy = torch.tensor(annotation["drone_point"], dtype=torch.float32, device=device).view(1, 1, 2)
    q_box = torch.tensor(annotation["drone_box"], dtype=torch.float32, device=device).view(1, 1, 4)
    gt_box = torch.tensor(annotation["satellite_box"], dtype=torch.float32, device=device).view(1, 4)
    text = annotation.get("drone_sentence", "")
    q_xy, q_box, text = apply_eval_prompt_mode(
        args.prompt_mode,
        q_xy,
        q_box,
        text,
    )
    steps = []

    while True:
        q_images = torch.from_numpy(
            np.stack([image_loader(root, path, [args.q_imgsz, args.q_imgsz]) for path in state_paths])
        ).float()[None].to(device)
        visited = torch.zeros((1, 54), dtype=torch.float32, device=device)
        visited[0, state_ids] = 1
        with torch.no_grad():
            outputs = model(
                q_images,
                satellite_image,
                q_xy,
                q_box,
                [text],
                policy_visited=visited,
                policy_state_lengths=torch.tensor([len(state_paths)], device=device),
                policy_last_view_ids=torch.tensor([state_ids[-1]], device=device),
            )
        current_iou = float(box_iou_cxcywh(outputs["policy_pred_boxes"], gt_box).item())
        # Persist normalized boxes so qualitative trajectory figures can be
        # rendered without rerunning the model.  Older episode files do not
        # contain these fields; consumers should treat them as legacy data.
        pred_box = [float(value) for value in outputs["policy_pred_boxes"][0].detach().cpu().tolist()]
        gt_box_record = [float(value) for value in gt_box[0].detach().cpu().tolist()]
        stop_probability = float(outputs["policy_stop_logits"].sigmoid().item())
        actions, stop_prediction, _ = two_head_action_predictions(
            outputs["policy_stop_logits"],
            outputs["policy_view_logits"],
            visited,
            available,
            stop_action_id=54,
            stop_threshold=args.stop_threshold,
        )
        action = int(actions.item())
        terminal = ""
        if len(state_paths) >= args.max_views:
            terminal = "max_views"
        elif bool(stop_prediction.item()):
            terminal = "policy_stop"
        candidate_gains = None
        if candidate_index is not None:
            candidate_gains = candidate_index.get((target_id, tuple(state_ids)))
        regret = matched_candidate_regret(
            candidate_gains,
            available[0].detach().cpu().numpy(),
            visited[0].detach().cpu().numpy(),
            action,
            bool(terminal),
        )
        step = {
            "state_view_ids": list(state_ids),
            "action": "STOP" if terminal else action,
            "iou": current_iou,
            "best_iou": current_iou,
            "pred_box": pred_box,
            "gt_box": gt_box_record,
            "stop_probability": stop_probability,
            "confidence": float(outputs["policy_pred_confidence"].item()),
        }
        if steps:
            step["best_iou"] = max(float(previous["best_iou"]) for previous in steps + [step])
        if regret is not None:
            step.update(regret)
        steps.append(step)
        if step_handle is not None:
            step_handle.write(json.dumps({
                "target_id": target_id,
                "source_row_index": source_row_index,
                "scene_id": satellite,
                "drone": line["drone_image_path"],
                "annotation_index": annotation_index,
                "step_index": len(steps) - 1,
                "step": step,
            }, ensure_ascii=False) + "\n")
            step_handle.flush()
        if terminal:
            return {
                "target_id": target_id,
                "source_row_index": source_row_index,
                "scene_id": satellite,
                "drone": line["drone_image_path"],
                "annotation_index": annotation_index,
                "final_iou": current_iou,
                "final_box": pred_box,
                "gt_box": gt_box_record,
                "views_used": len(state_paths),
                "extra_views": len(state_paths) - 1,
                "termination": terminal,
                "steps": steps,
            }
        if action not in view_index["id_to_path"]:
            raise RuntimeError(f"policy selected unavailable global view {action} for {satellite}")
        state_ids.append(action)
        state_paths.append(view_index["id_to_path"][action])


def summarize(episodes):
    final_ious = np.array([episode["final_iou"] for episode in episodes], dtype=np.float32)
    views = np.array([episode["views_used"] for episode in episodes], dtype=np.float32)
    regrets = [
        step["candidate_regret"]
        for episode in episodes for step in episode.get("steps", [])
        if "candidate_regret" in step
    ]
    return {
        "episodes": len(episodes),
        "mean_final_iou": float(final_ious.mean()) if len(final_ious) else 0.0,
        "success_at_025": float((final_ious >= 0.25).mean()) if len(final_ious) else 0.0,
        "success_at_050": float((final_ious >= 0.50).mean()) if len(final_ious) else 0.0,
        "success_at_070": float((final_ious >= 0.70).mean()) if len(final_ious) else 0.0,
        "mean_views_used": float(views.mean()) if len(views) else 0.0,
        "policy_stop_rate": float(
            np.mean([episode["termination"] == "policy_stop" for episode in episodes])
        ) if episodes else 0.0,
        "candidate_regret": float(np.mean(regrets)) if regrets else None,
        "candidate_regret_matched_steps": len(regrets),
    }



def main():
    args = parse_args()
    if (not args.serial_eval and torch.cuda.is_available() and args.prompt_mode == "all"
            and not args.candidate_manifest and args.max_scenarios is None
            and args.max_episodes_per_scenario is None):
        from experiments.fast_closed_loop import run
        return run(args)
    if args.max_views < 1:
        raise ValueError("--max_views must be >= 1")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = normalize_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if not 0.1 <= args.cuda_memory_fraction <= 1.0:
            raise ValueError("--cuda_memory_fraction must be in [0.1, 1.0]")
        torch.cuda.set_per_process_memory_fraction(
            args.cuda_memory_fraction, torch.cuda.current_device()
        )
        torch.set_num_threads(1)
    os.makedirs(args.output_dir, exist_ok=True)
    data_lines = np.load(os.path.join(root, args.data_file), allow_pickle=True)
    for source_row_index, line in enumerate(data_lines):
        line["_source_row_index"] = int(source_row_index)
    groups = group_by_satellite(data_lines)
    if args.scene_ids_file:
        with open(args.scene_ids_file, "r", encoding="utf-8") as handle:
            selected = json.load(handle)[args.scene_ids_key]
        missing = sorted(set(selected).difference(groups))
        if missing:
            raise ValueError(f"Selected scene IDs are absent from {args.data_file}: {missing[:3]}")
        scene_ids = list(selected)
    else:
        scene_ids = sorted(groups)
    if args.max_scenarios is not None:
        scene_ids = scene_ids[:args.max_scenarios]
    expected_keys = set()
    for satellite in scene_ids:
        keys = [make_target_id(args.data_file, row["_source_row_index"], index)
                for row in groups[satellite] for index in range(len(row["annotations"]))]
        if args.max_episodes_per_scenario is not None:
            keys = keys[:args.max_episodes_per_scenario]
        expected_keys.update(keys)
    model, payload = load_policy_model(args, device)
    view_index = build_view_index(data_lines)
    candidate_index = load_candidate_gains(args.candidate_manifest, os.path.join(root, args.data_file))
    episodes_path = Path(args.output_dir) / "episodes.jsonl"
    steps_path = Path(args.output_dir) / "steps.jsonl"
    progress_path = Path(args.output_dir) / "progress.json"
    episodes = []
    completed_keys = set()
    if episodes_path.is_file():
        with episodes_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    episode = json.loads(raw_line)
                except json.JSONDecodeError:
                    # A process killed during a final append may leave one
                    # incomplete line. Keep all preceding completed episodes.
                    continue
                if not episode.get("target_id"):
                    raise ValueError(
                        f"Refusing to resume legacy output directory {args.output_dir}: episodes.jsonl lacks target_id"
                    )
                if episode["target_id"] in completed_keys:
                    raise ValueError(f"Refusing duplicate target_id in resumed episodes: {episode['target_id']}")
                episodes.append(episode)
                completed_keys.add(episode["target_id"])
    if not completed_keys <= expected_keys:
        raise ValueError("Existing rollout records do not match the requested evaluation targets")
    for prior_path, identity_key in ((steps_path, "target_id"), (progress_path, "completed_target_ids")):
        if prior_path.is_file():
            with prior_path.open("r", encoding="utf-8") as handle:
                raw = (handle.read() if prior_path.suffix == ".json" else handle.readline()).strip()
            if raw:
                prior_payload = json.loads(raw)
                if not prior_payload.get(identity_key):
                    raise ValueError(
                        f"Refusing to resume legacy output directory {args.output_dir}: {prior_path.name} lacks {identity_key}"
                    )
    append_handle = episodes_path.open("a", encoding="utf-8")
    step_handle = steps_path.open("a", encoding="utf-8")
    for satellite in tqdm(scene_ids, desc="Closed-loop scenes"):
        episode_count = 0
        for line in groups[satellite]:
            source_row_index = int(line["_source_row_index"])
            for annotation_index in range(len(line["annotations"])):
                episode_key = make_target_id(args.data_file, source_row_index, annotation_index)
                if episode_key not in expected_keys:
                    continue
                if episode_key in completed_keys:
                    episode_count += 1
                    continue
                episode = run_episode(
                    model, root, satellite, line, annotation_index, source_row_index, episode_key,
                    view_index[satellite], args, device,
                    candidate_index=candidate_index,
                    step_handle=step_handle,
                )
                episodes.append(episode)
                completed_keys.add(episode_key)
                append_handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
                append_handle.flush()
                episode_count += 1
                if args.max_episodes_per_scenario is not None and episode_count >= args.max_episodes_per_scenario:
                    break
            if args.max_episodes_per_scenario is not None and episode_count >= args.max_episodes_per_scenario:
                break
        with progress_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "completed_scenes": scene_ids[: scene_ids.index(satellite) + 1],
                    "completed_episodes": len(episodes),
                    "completed_target_ids": sorted(completed_keys),
                    "total_scenes": len(scene_ids),
                    "episodes_file": str(episodes_path),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
    append_handle.close()
    step_handle.close()
    summary = summarize(episodes)
    if len(completed_keys) != len(episodes):
        raise ValueError("closed-loop output contains duplicate target episodes")
    if completed_keys != expected_keys:
        raise ValueError(
            f"Incomplete or unexpected rollout coverage: expected {len(expected_keys)} "
            f"unique targets, got {len(completed_keys)}"
        )
    summary.update(
        {
            "policy_checkpoint": args.policy_checkpoint,
            "base_weights": payload["base_weights"],
            "data_file": args.data_file,
            "max_views": args.max_views,
            "stop_threshold": args.stop_threshold,
            "prompt_mode": args.prompt_mode,
            "max_scenarios": args.max_scenarios,
            "scene_ids_file": args.scene_ids_file,
            "scene_ids_key": args.scene_ids_key if args.scene_ids_file else "",
            "candidate_manifest": args.candidate_manifest,
            "unique_target_episodes": len(completed_keys),
        }
    )
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "episodes.jsonl"), "w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
