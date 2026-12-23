"""Manifest v3 identity and integrity checks shared by policy workflows."""

from __future__ import annotations

import hashlib
from pathlib import Path


MANIFEST_VERSION = 3
TARGET_ID_SCHEME = "<data_file>:<source_row_index>:<annotation_index>"


def make_target_id(data_file, source_row_index, annotation_index):
    """Return the stable identity of one original MoP annotation.

    ``annotation_index`` is local to a numpy row, so it is deliberately never
    used without ``source_row_index``.
    """
    return f"{data_file}:{int(source_row_index)}:{int(annotation_index)}"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_version_error(manifest_path, version):
    return (
        f"Refusing policy manifest {manifest_path}: manifest version {version!r} is contaminated/legacy. "
        "Policy training and formal evaluation require manifest v3 because older manifests can reuse "
        "(drone_path, annotation_index) prompts across distinct numpy rows. Regenerate candidate gains."
    )


def require_manifest_v3(manifest, manifest_path="<in-memory>", data_path=None):
    metadata = manifest.get("metadata", {})
    version = metadata.get("version")
    if version != MANIFEST_VERSION:
        raise ValueError(manifest_version_error(manifest_path, version))
    required = ("target_id_scheme", "source_data_sha256", "data_file")
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ValueError(f"Manifest v3 {manifest_path} misses required metadata: {', '.join(missing)}")
    if metadata["target_id_scheme"] != TARGET_ID_SCHEME:
        raise ValueError(f"Unsupported target_id_scheme in {manifest_path}: {metadata['target_id_scheme']!r}")
    if data_path is not None:
        actual = sha256_file(data_path)
        if actual != metadata["source_data_sha256"]:
            raise ValueError(
                f"Manifest v3 source_data_sha256 mismatch for {manifest_path}; data file changed or manifest is invalid"
            )
    return metadata


def audit_manifest_v3(manifest, manifest_path="<in-memory>", data_path=None, candidate_gains=None):
    """Fail closed on every invariant needed to train/evaluate a policy safely."""
    metadata = require_manifest_v3(manifest, manifest_path, data_path=data_path)
    records = manifest.get("records", [])
    samples = manifest.get("policy_samples", [])
    record_ids = [record.get("target_id") for record in records]
    if any(not target_id for target_id in record_ids) or len(set(record_ids)) != len(record_ids):
        raise ValueError(f"Manifest v3 {manifest_path} has missing or duplicate target_id records")
    record_by_id = {record["target_id"]: record for record in records}
    state_keys = set()
    for row, sample in enumerate(samples):
        target_id = sample.get("target_id")
        if target_id not in record_by_id:
            raise ValueError(f"Manifest v3 {manifest_path} sample {row} has unknown target_id")
        key = (target_id, tuple(int(value) for value in sample.get("state_view_ids", [])))
        if key in state_keys:
            raise ValueError(f"Manifest v3 {manifest_path} has duplicate policy state {key}")
        state_keys.add(key)
        record = record_by_id[target_id]
        for field in ("source_row_index", "annotation_index", "scene_id", "drone_path"):
            if sample.get(field) != record.get(field):
                raise ValueError(f"Manifest v3 {manifest_path} sample {row} does not align with its record: {field}")
    if int(metadata.get("num_records", len(records))) != len(records):
        raise ValueError(f"Manifest v3 {manifest_path} num_records metadata mismatch")
    if int(metadata.get("num_policy_samples", len(samples))) != len(samples):
        raise ValueError(f"Manifest v3 {manifest_path} num_policy_samples metadata mismatch")
    if candidate_gains is not None:
        if candidate_gains["gain"].shape[0] != len(samples):
            raise ValueError(f"Manifest v3 {manifest_path} candidate-gain rows do not align with policy samples")
        for row, sample in enumerate(samples):
            if int(sample.get("candidate_target_index", row)) != row:
                raise ValueError(f"Manifest v3 {manifest_path} candidate row is misaligned at sample {row}")
    return {"records": len(records), "policy_samples": len(samples), "unique_states": len(state_keys)}


def index_data_targets(data_lines, data_file):
    """Index raw annotations by v3 ID without lossy scene/drone grouping."""
    index = {}
    for source_row_index, line in enumerate(data_lines):
        for annotation_index, annotation in enumerate(line["annotations"]):
            target_id = make_target_id(data_file, source_row_index, annotation_index)
            if target_id in index:
                raise AssertionError(f"duplicate generated target id: {target_id}")
            index[target_id] = (line, annotation, source_row_index, annotation_index)
    return index
