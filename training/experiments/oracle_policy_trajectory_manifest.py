"""
Build policy-imitation trajectories from greedy Oracle view selection.

The manifest is intended for the policy dataset stage only: it records the
visited view state and the next action label at each step. It does not train the
policy head and does not change model weights.
"""

import argparse
import datetime
import json
import os
import pickle
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "log" / "matplotlib"))

import numpy as np
from tqdm import tqdm
from utils.policy_manifest import MANIFEST_VERSION, TARGET_ID_SCHEME, audit_manifest_v3, make_target_id


STOP_ACTION_NAME = "STOP"
GLOBAL_NUM_VIEWS = 54
ENVIRONMENT_TERMINAL_REASONS = {"max_steps", "no_candidates", "decode_failed"}


def parse_args():
    parser = argparse.ArgumentParser(description="Build Oracle policy trajectory manifest")
    parser.add_argument("--weights", default=str(PROJECT_ROOT.parent / "checkpoints/init.pth"), type=str)
    parser.add_argument("--dinov2_path", default=str(PROJECT_ROOT / "assets/models/dinov2-base"), type=str)
    parser.add_argument("--clip_path", default=str(PROJECT_ROOT / "assets/clip/ViT-L-14.pt"), type=str)
    parser.add_argument("--data_root", default="/path/to/", type=str)
    parser.add_argument("--data_file", default="train_MoP.npy", type=str)
    parser.add_argument("--re_imgsz", default=512, type=int)
    parser.add_argument("--q_imgsz", default=512, type=int)
    parser.add_argument("--backbone", default="dino", type=str)
    parser.add_argument("--embed_dim", default=256, type=int)
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--max_scenarios", default=20, type=int)
    parser.add_argument("--start_offset", default=0, type=int)
    parser.add_argument("--scene_ids_file", default="", type=str,
                        help="JSON file with an explicit scene list; used for v3 pilot/shard generation")
    parser.add_argument("--scene_ids_key", default="scene_ids", type=str)
    parser.add_argument("--max_records_per_scenario", default=None, type=int)
    parser.add_argument("--max_policy_steps", default=3, type=int,
                        help="maximum number of UAV views in each trajectory, including the start view")
    parser.add_argument("--gain_threshold", default=0.05, type=float,
                        help="stop when the best remaining view gain is <= this value")
    parser.add_argument("--success_iou_threshold", default=0.5, type=float,
                        help="single-view IoU above this value receives an immediate STOP label")
    parser.add_argument("--refine_mode", default="adaptor", choices=["base", "adaptor"],
                        help="base reuses transform_query for every step; adaptor uses transform_new_query after step 1")
    parser.add_argument("--output_dir", default="", type=str)
    parser.add_argument(
        "--record_candidate_gains",
        action="store_true",
        help="write dense per-action Oracle gains to candidate_gains.npz aligned with policy_samples",
    )
    parser.add_argument("--allow_non_train_file", action="store_true",
                        help="allow data_file names containing 'test'; disabled by default to prevent leakage")
    return parser.parse_args()


def default_output_dir():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(
        PROJECT_ROOT
        / "log"
        / "experiments"
        / f"oracle_policy_trajectory_{timestamp}"
        / "oracle"
        / "policy_trajectory_manifest"
    )


def build_view_index(data_lines):
    grouped = {}
    for line in data_lines:
        satellite = line["satellite_image_path"]
        grouped.setdefault(satellite, set()).add(line["drone_image_path"])

    view_index = {}
    for satellite, drone_paths in grouped.items():
        path_to_id = {}
        id_to_path = {}
        available_mask = [0] * GLOBAL_NUM_VIEWS
        for path in sorted(drone_paths):
            view_id = parse_global_view_id(path)
            if view_id in id_to_path:
                raise ValueError(
                    f"Duplicate global view id {view_id} for satellite={satellite}: "
                    f"{id_to_path[view_id]} and {path}"
                )
            path_to_id[path] = view_id
            id_to_path[view_id] = path
            available_mask[view_id] = 1
        view_index[satellite] = {
            "num_views": len(path_to_id),
            "path_to_id": path_to_id,
            "id_to_path": id_to_path,
            "available_mask": available_mask,
        }
    return view_index


def parse_global_view_id(path):
    match = re.search(r"image-(\d+)\.(?:jpeg|jpg|png)$", path, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot derive global view id from path: {path}")
    view_id = int(match.group(1)) - 1
    if not 0 <= view_id < GLOBAL_NUM_VIEWS:
        raise ValueError(f"View id out of range for {path}: {view_id}")
    return view_id


def choose_best_candidate(candidate_results, gain_threshold):
    if not candidate_results:
        return None
    best = max(candidate_results, key=lambda item: item["gain"])
    if float(best["gain"]) <= gain_threshold:
        return None
    return best


def make_candidate_gain_targets(candidate_results, path_to_id):
    """Build a dense global-view gain vector for one decision state.

    The returned values are Oracle-only labels. They are never exposed to the
    policy at inference time; ``NaN`` denotes a view that was not a valid
    remaining candidate in this state.
    """
    gains = np.full(GLOBAL_NUM_VIEWS, np.nan, dtype=np.float32)
    for result in candidate_results:
        view_id = int(path_to_id[result["candidate"]])
        gains[view_id] = float(result["gain"])
    valid = np.isfinite(gains)
    return {
        "gain": gains,
        "recorded": True,
        "oracle_gain": float(gains[valid].max()) if valid.any() else float("nan"),
    }


def make_view_step(state_view_ids, state_view_paths, target_view_id, target_view_path,
                   iou_before, iou_after, gain, confidence):
    return {
        "state_view_ids": list(state_view_ids),
        "state_view_paths": list(state_view_paths),
        "target_action": int(target_view_id),
        "target_action_name": "view",
        "target_view_path": target_view_path,
        "is_stop": False,
        "iou_before": float(iou_before),
        "iou_after": float(iou_after),
        "gain": float(gain),
        "confidence": None if confidence is None else float(confidence),
        "stop_reason": "",
        "is_environment_terminal": False,
    }


def make_stop_step(state_view_ids, state_view_paths, stop_action_id, iou_before, reason):
    return {
        "state_view_ids": list(state_view_ids),
        "state_view_paths": list(state_view_paths),
        "target_action": int(stop_action_id),
        "target_action_name": STOP_ACTION_NAME,
        "target_view_path": "",
        "is_stop": True,
        "iou_before": float(iou_before),
        "iou_after": float(iou_before),
        "gain": 0.0,
        "confidence": None,
        "stop_reason": reason,
        "is_environment_terminal": reason in ENVIRONMENT_TERMINAL_REASONS,
    }


def _visited_vector(state_view_ids, num_views=GLOBAL_NUM_VIEWS):
    visited = [0] * num_views
    for view_id in state_view_ids:
        view_id = int(view_id)
        if not 0 <= view_id < num_views:
            raise ValueError(f"Visited global view id out of range: {view_id}")
        visited[view_id] = 1
    return visited


def build_policy_samples(records, view_index, stop_action_id):
    samples = []
    for record in records:
        satellite = record["satellite"]
        available = list(view_index[satellite]["available_mask"])
        for step in record["steps"]:
            state_view_ids = list(step["state_view_ids"])
            visited = _visited_vector(state_view_ids)
            target_action = int(step["target_action"])
            if not step["is_stop"]:
                if not available[target_action]:
                    raise ValueError(f"View target is unavailable: {target_action}")
                if visited[target_action]:
                    raise ValueError(f"View target is already visited: {target_action}")
            sample = {
                "satellite": satellite,
                "drone": record["drone"],
                "annotation_index": int(record["annotation_index"]),
                "state_view_ids": state_view_ids,
                "state_view_paths": list(step["state_view_paths"]),
                "visited": visited,
                "available": available,
                "target_action": target_action,
                "target_action_name": step["target_action_name"],
                "target_view_path": step["target_view_path"],
                "is_stop": bool(step["is_stop"]),
                "iou_before": float(step["iou_before"]),
                "iou_after": float(step["iou_after"]),
                "gain": float(step["gain"]),
                "stop_reason": step["stop_reason"],
                "is_environment_terminal": bool(step["is_environment_terminal"]),
            }
            for identity_field in ("target_id", "source_row_index", "scene_id", "drone_path"):
                if identity_field in record:
                    sample[identity_field] = record[identity_field]
            samples.append(sample)
    return samples


def set_refine_mode(mode):
    if mode == "base":
        return
    from experiments import oracle_refine

    def refine_query_step(model, step, proj, qmask, query, qpos):
        if step == 0 or not hasattr(model, "transform_new_query"):
            return model.transform_query(proj, qmask, query, qpos)[0][-1]
        return model.transform_new_query(proj, qmask, query, qpos)[0][-1]

    oracle_refine.refine_query_step = refine_query_step


def load_model(args, device):
    from LAM.LAM import LAM
    from utils.training_mv_helpers import load_matching_weights

    model = LAM(
        args.backbone, "sine", 256, args.embed_dim, 1, 100,
        [args.q_imgsz, args.q_imgsz], device, False, False, False,
        dinov2_path=args.dinov2_path, clip_path=args.clip_path,
    )
    load_key, no_load_key, init_report = load_matching_weights(
        model,
        args.weights,
        device,
        init_query_from_transformer=True,
    )
    model.to(device)
    model.eval()
    return model, load_key, no_load_key, init_report


def build_policy_records_for_scenario(model, samples, view_index, input_shape, data_root, device,
                                      max_policy_steps, gain_threshold, success_iou_threshold,
                                      record_candidate_gains=False):
    import torch
    from experiments import oracle_refine
    from utils.utils_bbox import DecodeBox

    satellite = samples[0]["satellite_image_path"]
    satellite_view_index = view_index[satellite]
    path_to_id = satellite_view_index["path_to_id"]
    stop_action_id = GLOBAL_NUM_VIEWS
    decode_box = DecodeBox()
    input_shape_tensor = torch.tensor([input_shape], device=device)

    with torch.no_grad():
        img_cache, prompt_cache, sat_cache = oracle_refine.cache_scenario_features(
            model, samples, input_shape, data_root, device
        )
    all_drone_paths = sorted(img_cache.keys())
    records = []

    for sample in samples:
        drone_path = sample["drone_image_path"]
        for ann_idx, ann in enumerate(sample["annotations"]):
            target_id = sample["_target_ids"][ann_idx]
            cache_key = target_id
            bbox_single, conf_single, enhanced_single = oracle_refine.single_view_predict(
                model,
                img_cache,
                prompt_cache,
                cache_key,
                sat_cache,
                device,
                decode_box,
                input_shape_tensor,
            )
            if bbox_single is None:
                records.append(_decode_failed_record(
                    satellite, drone_path, ann_idx, path_to_id, stop_action_id,
                    target_id=target_id,
                    source_row_index=sample["_source_row_index"],
                ))
                continue

            gt_box = np.array(ann["satellite_box"], dtype=np.float32)
            gt_box_t = torch.from_numpy(np.array([gt_box])).type(torch.FloatTensor).to(device)
            iou_current = oracle_refine.compute_iou(bbox_single, gt_box_t, input_shape)

            state_view_paths = [drone_path]
            state_view_ids = [path_to_id[drone_path]]
            steps = []
            query = enhanced_single[-1]
            stop_reason = ""

            if iou_current > success_iou_threshold:
                stop_reason = "single_success"
            else:
                while len(state_view_paths) < max_policy_steps:
                    candidates = [path for path in all_drone_paths if path not in set(state_view_paths)]
                    if not candidates:
                        stop_reason = "no_candidates"
                        break

                    candidate_results = oracle_refine.score_candidate_batch(
                        model,
                        img_cache,
                        candidates,
                        query,
                        len(state_view_paths),
                        sat_cache,
                        gt_box_t,
                        input_shape,
                        device,
                        decode_box,
                        input_shape_tensor,
                        iou_current,
                    )
                    candidate_targets = None
                    if record_candidate_gains:
                        candidate_targets = make_candidate_gain_targets(
                            candidate_results,
                            path_to_id,
                        )
                    best = choose_best_candidate(candidate_results, gain_threshold)
                    if best is None:
                        stop_reason = "gain_below_threshold"
                        stop_candidate_targets = candidate_targets
                        break

                    target_path = best["candidate"]
                    target_view_id = path_to_id[target_path]
                    view_step = make_view_step(
                        state_view_ids,
                        state_view_paths,
                        target_view_id,
                        target_path,
                        iou_current,
                        best["iou"],
                        best["gain"],
                        best.get("conf"),
                    )
                    if candidate_targets is not None:
                        view_step["_candidate_targets"] = candidate_targets
                    steps.append(view_step)
                    state_view_paths = state_view_paths + [target_path]
                    state_view_ids = state_view_ids + [target_view_id]
                    iou_current = float(best["iou"])
                    query = best["query"]

                if not stop_reason:
                    stop_reason = "max_steps"

            stop_step = make_stop_step(
                state_view_ids,
                state_view_paths,
                stop_action_id,
                iou_current,
                stop_reason,
            )
            if record_candidate_gains and stop_reason == "gain_below_threshold":
                stop_step["_candidate_targets"] = stop_candidate_targets
            steps.append(stop_step)

            records.append({
                "target_id": target_id,
                "source_row_index": int(sample["_source_row_index"]),
                "scene_id": satellite,
                "drone_path": drone_path,
                "satellite": satellite,
                "drone": drone_path,
                "annotation_index": int(ann_idx),
                "start_view_id": int(path_to_id[drone_path]),
                "trajectory_view_ids": list(state_view_ids),
                "trajectory_view_paths": list(state_view_paths),
                "steps": steps,
                "iou_single": float(steps[0]["iou_before"]),
                "iou_final": float(iou_current),
                "conf_single": None if conf_single is None else float(conf_single),
                "is_single_success": bool(steps[-1]["stop_reason"] == "single_success"),
                "stop_reason": steps[-1]["stop_reason"],
            })

    del img_cache, prompt_cache, sat_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def _decode_failed_record(satellite, drone_path, ann_idx, path_to_id, stop_action_id, *, target_id, source_row_index):
    view_id = path_to_id[drone_path]
    return {
        "target_id": target_id,
        "source_row_index": int(source_row_index),
        "scene_id": satellite,
        "drone_path": drone_path,
        "satellite": satellite,
        "drone": drone_path,
        "annotation_index": int(ann_idx),
        "start_view_id": int(view_id),
        "trajectory_view_ids": [int(view_id)],
        "trajectory_view_paths": [drone_path],
        "steps": [
            make_stop_step(
                [view_id],
                [drone_path],
                stop_action_id,
                0.0,
                "decode_failed",
            )
        ],
        "iou_single": 0.0,
        "iou_final": 0.0,
        "conf_single": None,
        "is_single_success": False,
        "stop_reason": "decode_failed",
    }


def build_manifest(model, scenario_groups, data_lines, args, device):
    view_index = build_view_index(data_lines)
    if args.scene_ids_file:
        with open(args.scene_ids_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload.get(args.scene_ids_key), list):
            raise ValueError(f"{args.scene_ids_file} has no list named {args.scene_ids_key}")
        scenario_keys = [str(scene_id) for scene_id in payload[args.scene_ids_key]]
        missing = sorted(set(scenario_keys).difference(scenario_groups))
        if missing:
            raise ValueError(f"Selected scene IDs are absent from {args.data_file}: {missing[:3]}")
        if len(set(scenario_keys)) != len(scenario_keys):
            raise ValueError("selected scene IDs must be unique")
    else:
        scenario_keys = list(scenario_groups.keys())
    if args.max_scenarios is not None:
        scenario_keys = scenario_keys[args.start_offset:args.start_offset + args.max_scenarios]
    else:
        scenario_keys = scenario_keys[args.start_offset:]

    records = []
    input_shape = [args.re_imgsz, args.re_imgsz]
    for satellite in tqdm(scenario_keys, desc="Policy trajectory scenarios"):
        samples = scenario_groups[satellite]
        if args.max_records_per_scenario is not None:
            samples = samples[:args.max_records_per_scenario]
        if not samples:
            continue
        records.extend(
            build_policy_records_for_scenario(
                model,
                samples,
                view_index,
                input_shape,
                args.data_root,
                device,
                args.max_policy_steps,
                args.gain_threshold,
                args.success_iou_threshold,
                args.record_candidate_gains,
            )
        )

    stop_action_id = GLOBAL_NUM_VIEWS
    policy_samples = build_policy_samples_with_global_stop(records, view_index, stop_action_id)
    candidate_targets = None
    if args.record_candidate_gains:
        candidate_targets = pack_candidate_gain_targets(policy_samples)
        for record in records:
            for step in record["steps"]:
                step.pop("_candidate_targets", None)
    return {
        "metadata": {
            "version": MANIFEST_VERSION,
            "weights": args.weights,
            "data_file": args.data_file,
            "target_id_scheme": TARGET_ID_SCHEME,
            "source_data_sha256": args.source_data_sha256,
            "data_root": args.data_root,
            "refine_mode": args.refine_mode,
            "gain_threshold": args.gain_threshold,
            "success_iou_threshold": args.success_iou_threshold,
            "max_policy_steps": args.max_policy_steps,
            "record_candidate_gains": bool(args.record_candidate_gains),
            "action_space_size": stop_action_id + 1,
            "stop_action_id": stop_action_id,
            "stop_action_name": STOP_ACTION_NAME,
            "num_records": len(records),
            "num_policy_samples": len(policy_samples),
        },
        "view_index": view_index,
        "records": records,
        "policy_samples": policy_samples,
        "_candidate_targets": candidate_targets,
    }


def build_policy_samples_with_global_stop(records, view_index, stop_action_id):
    samples = []
    for record in records:
        satellite = record["satellite"]
        available = list(view_index[satellite]["available_mask"])
        for step in record["steps"]:
            state_view_ids = list(step["state_view_ids"])
            target_action = int(step["target_action"])
            if step["is_stop"]:
                target_action = int(stop_action_id)
            visited = _visited_vector(state_view_ids)
            if not step["is_stop"]:
                if not available[target_action]:
                    raise ValueError(f"View target is unavailable: {target_action}")
                if visited[target_action]:
                    raise ValueError(f"View target is already visited: {target_action}")
            sample = {
                "target_id": record["target_id"],
                "source_row_index": int(record["source_row_index"]),
                "satellite": satellite,
                "scene_id": satellite,
                "drone_path": record["drone_path"],
                "drone": record["drone"],
                "annotation_index": int(record["annotation_index"]),
                "state_view_ids": state_view_ids,
                "state_view_paths": list(step["state_view_paths"]),
                "visited": visited,
                "available": available,
                "target_action": target_action,
                "target_action_name": step["target_action_name"],
                "target_view_path": step["target_view_path"],
                "is_stop": bool(step["is_stop"]),
                "iou_before": float(step["iou_before"]),
                "iou_after": float(step["iou_after"]),
                "current_iou": float(step["iou_before"]),
                "gain": float(step["gain"]),
                "step_index": len(state_view_ids),
                "stop_reason": step["stop_reason"],
                "is_environment_terminal": bool(step["is_environment_terminal"]),
            }
            if "_candidate_targets" in step:
                sample["_candidate_targets"] = step["_candidate_targets"]
            samples.append(sample)
    return samples


def pack_candidate_gain_targets(policy_samples):
    """Move dense Oracle labels into one compact table aligned with samples."""
    sample_count = len(policy_samples)
    gains = np.full((sample_count, GLOBAL_NUM_VIEWS), np.nan, dtype=np.float32)
    recorded = np.zeros(sample_count, dtype=np.bool_)
    oracle_gain = np.full(sample_count, np.nan, dtype=np.float32)
    for index, sample in enumerate(policy_samples):
        targets = sample.pop("_candidate_targets", None)
        sample["candidate_target_index"] = index
        if targets is None:
            continue
        gains[index] = targets["gain"]
        recorded[index] = bool(targets["recorded"])
        oracle_gain[index] = float(targets["oracle_gain"])
    return {
        "gain": gains,
        "recorded": recorded,
        "oracle_gain": oracle_gain,
    }


def write_outputs(manifest, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    candidate_targets = manifest.pop("_candidate_targets", None)
    if candidate_targets is not None:
        candidate_gain_file = "candidate_gains.npz"
        np.savez_compressed(
            os.path.join(output_dir, candidate_gain_file),
            **candidate_targets,
        )
        manifest["metadata"]["candidate_gain_file"] = candidate_gain_file
        manifest["metadata"]["candidate_gain_alignment"] = "row i matches policy_samples[i]"
    audit_manifest_v3(manifest, "new manifest", candidate_gains=candidate_targets)
    manifest_path = os.path.join(output_dir, "manifest.pkl")
    with open(manifest_path, "wb") as handle:
        pickle.dump(manifest, handle)

    summary = {
        "metadata": manifest["metadata"],
        "stop_reasons": {},
    }
    for record in manifest["records"]:
        reason = record["stop_reason"]
        summary["stop_reasons"][reason] = summary["stop_reasons"].get(reason, 0) + 1

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    return manifest_path, summary_path


def main():
    args = parse_args()
    if "test" in Path(args.data_file).name.lower() and not args.allow_non_train_file:
        raise ValueError(
            "Refusing to build a policy training manifest from a test split. "
            "Use --allow_non_train_file only for explicit diagnostics."
        )
    if args.max_policy_steps < 1:
        raise ValueError("--max_policy_steps must be >= 1")

    import torch
    from experiments import oracle_refine
    from utils.policy_manifest import sha256_file

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.data_root = args.data_root if args.data_root.endswith(os.sep) else args.data_root + os.sep
    output_dir = args.output_dir or default_output_dir()

    data_path = os.path.join(args.data_root, args.data_file)
    print(f"Loading data from {data_path}")
    data_lines = np.load(data_path, allow_pickle=True)
    args.source_data_sha256 = sha256_file(data_path)
    for source_row_index, line in enumerate(data_lines):
        line["_source_row_index"] = int(source_row_index)
        line["_target_ids"] = [
            make_target_id(args.data_file, source_row_index, annotation_index)
            for annotation_index in range(len(line["annotations"]))
        ]
    scenario_groups = oracle_refine.group_by_satellite(data_lines)

    set_refine_mode(args.refine_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        fraction = os.environ.get("ACTIVEMOPT_CUDA_MEMORY_FRACTION")
        if fraction:
            torch.cuda.set_per_process_memory_fraction(float(fraction), torch.cuda.current_device() if device.index is None else device.index)
    print(f"Loading model from {args.weights} on {device}")
    model, load_key, no_load_key, init_report = load_model(args, device)
    print(f"Loaded keys: {len(load_key)}, skipped keys: {len(no_load_key)}")
    print(f"Init report: {init_report}")

    manifest = build_manifest(model, scenario_groups, data_lines, args, device)
    manifest["metadata"]["loaded_key_count"] = len(load_key)
    manifest["metadata"]["skipped_key_count"] = len(no_load_key)
    manifest["metadata"]["init_report"] = init_report
    manifest_path, summary_path = write_outputs(manifest, output_dir)

    print(f"Policy records: {manifest['metadata']['num_records']}")
    print(f"Policy samples: {manifest['metadata']['num_policy_samples']}")
    print(f"Manifest saved to {manifest_path}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
