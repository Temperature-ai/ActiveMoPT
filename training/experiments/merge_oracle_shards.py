"""Merge candidate-gain manifest shards into one reusable dataset split."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.policy_manifest import audit_manifest_v3


def parse_args():
    parser = argparse.ArgumentParser(description="Merge Oracle candidate-gain shards")
    parser.add_argument("--shards", nargs="+", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    return parser.parse_args()


def load_shard(directory):
    with open(directory / "manifest.pkl", "rb") as handle:
        manifest = pickle.load(handle)
    gains = np.load(directory / manifest["metadata"]["candidate_gain_file"])
    audit_manifest_v3(manifest, directory / "manifest.pkl", candidate_gains=gains)
    return manifest, {key: gains[key] for key in gains.files}


def merge_shards(shards):
    manifests = []
    target_tables = []
    for shard in shards:
        manifest, targets = load_shard(shard)
        manifests.append(manifest)
        target_tables.append(targets)
    if not manifests:
        raise ValueError("No shards supplied")

    reference = manifests[0]["metadata"]
    for manifest in manifests[1:]:
        metadata = manifest["metadata"]
        for key in (
            "weights", "data_file", "refine_mode", "gain_threshold",
            "success_iou_threshold", "max_policy_steps", "action_space_size", "stop_action_id",
            "version", "target_id_scheme", "source_data_sha256",
        ):
            if metadata.get(key) != reference.get(key):
                raise ValueError(f"Shard metadata mismatch for {key}")

    merged_samples = []
    merged_records = []
    merged_view_index = {}
    offset = 0
    for manifest, targets in zip(manifests, target_tables):
        for sample in manifest["policy_samples"]:
            copied = dict(sample)
            if copied.get("candidate_target_index") is not None:
                copied["candidate_target_index"] = int(copied["candidate_target_index"]) + offset
            merged_samples.append(copied)
        for scene_id, index in manifest["view_index"].items():
            if scene_id in merged_view_index and merged_view_index[scene_id] != index:
                raise ValueError(f"Inconsistent view index for scene: {scene_id}")
            merged_view_index[scene_id] = index
        merged_records.extend(manifest["records"])
        offset += targets["gain"].shape[0]

    metadata = dict(reference)
    metadata.update(
        {
            "num_records": len(merged_records),
            "num_policy_samples": len(merged_samples),
            "candidate_gain_file": "candidate_gains.npz",
            "candidate_gain_alignment": "row i matches policy_samples[i]",
            "source_shards": [str(path) for path in shards],
        }
    )
    target_keys = target_tables[0].keys()
    merged_targets = {
        key: np.concatenate([table[key] for table in target_tables], axis=0)
        for key in target_keys
    }
    merged = {
        "metadata": metadata,
        "view_index": merged_view_index,
        "records": merged_records,
        "policy_samples": merged_samples,
    }
    audit_manifest_v3(merged, "merged manifest", candidate_gains=merged_targets)
    return merged, merged_targets


def main():
    args = parse_args()
    manifest, targets = merge_shards(args.shards)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "candidate_gains.npz", **targets)
    with open(args.output_dir / "manifest.pkl", "wb") as handle:
        pickle.dump(manifest, handle)
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": manifest["metadata"],
                "train_scene_count": len(manifest["view_index"]),
                "val_scene_count": 0,
                "candidate_gain_shape": list(targets["gain"].shape),
                "candidate_gain_recorded_rows": int(targets["recorded"].sum()),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps({"records": len(manifest["records"]), "samples": len(manifest["policy_samples"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
