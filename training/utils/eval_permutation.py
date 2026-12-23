from collections import defaultdict
from pathlib import Path

import numpy as np


PLAN_VERSION = 1


def _line_key(line):
    return line["satellite_image_path"], line["drone_image_path"]


def _group_by_satellite(data_lines):
    groups = defaultdict(list)
    for line in data_lines:
        groups[line["satellite_image_path"]].append(line)
    return groups


def build_eval_view_plan(data_lines, seed=11, max_views=4):
    rng = np.random.default_rng(seed)
    records = []
    groups = _group_by_satellite(data_lines)

    for sat_path in sorted(groups):
        scene_lines = groups[sat_path]
        paths = sorted({line["drone_image_path"] for line in scene_lines})
        for base_path in paths:
            candidates = np.array([path for path in paths if path != base_path], dtype=object)
            rng.shuffle(candidates)
            view_order = [base_path] + candidates.tolist()
            max_k = min(max_views, len(view_order))
            random_k = int(rng.integers(1, max_k + 1))
            records.append(
                {
                    "satellite_image_path": sat_path,
                    "drone_image_path": base_path,
                    "view_order": view_order,
                    "random_k": random_k,
                }
            )
    return {
        "version": PLAN_VERSION,
        "seed": seed,
        "max_views": max_views,
        "records": records,
    }


def index_eval_view_plan(plan):
    records = plan["records"] if isinstance(plan, dict) else plan
    return {
        (record["satellite_image_path"], record["drone_image_path"]): record
        for record in records
    }


def _plan_matches_data(plan, data_lines, max_views):
    if not isinstance(plan, dict) or plan.get("version") != PLAN_VERSION:
        return False
    if int(plan.get("max_views", -1)) != int(max_views):
        return False

    plan_index = index_eval_view_plan(plan)
    groups = _group_by_satellite(data_lines)
    for sat_path, scene_lines in groups.items():
        scene_paths = {line["drone_image_path"] for line in scene_lines}
        for base_path in scene_paths:
            record = plan_index.get((sat_path, base_path))
            if record is None:
                return False
            view_order = record.get("view_order", [])
            if not view_order or view_order[0] != base_path:
                return False
            if set(view_order) != scene_paths:
                return False
    return True


def load_or_create_eval_view_plan(path, data_lines, seed=11, max_views=4):
    path = Path(path)
    if path.exists():
        try:
            loaded = np.load(path, allow_pickle=True).item()
            if _plan_matches_data(loaded, data_lines, max_views):
                return loaded, False
        except Exception as exc:
            print(f"Rebuilding eval view plan because {path} could not be loaded: {exc}")

    plan = build_eval_view_plan(data_lines, seed=seed, max_views=max_views)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, plan, allow_pickle=True)
    return plan, True


def select_eval_views(plan_index, scene_lines, base_line, mode):
    record = plan_index[_line_key(base_line)]
    scene_paths = {line["drone_image_path"] for line in scene_lines}
    view_order = [path for path in record["view_order"] if path in scene_paths]
    if not view_order or view_order[0] != base_line["drone_image_path"]:
        view_order = [base_line["drone_image_path"]] + [
            path for path in view_order if path != base_line["drone_image_path"]
        ]

    view_count = int(record["random_k"]) if mode == "random" else int(mode)
    if len(view_order) < view_count:
        return None
    return view_order[:view_count]
