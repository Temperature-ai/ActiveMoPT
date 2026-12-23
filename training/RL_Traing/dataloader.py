"""Online episode data and exact-state candidate-gain cache for GRPO."""

import json
import pickle
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval_multiview import load_letterboxed_image
from experiments.oracle_policy_trajectory_manifest import build_view_index
from utils.policy_manifest import audit_manifest_v3, make_target_id


class ImageLRUCache:
    """Bounded per-process cache for decoded, resized float32 images."""

    def __init__(self, max_items):
        self.max_items = int(max_items)
        if self.max_items < 1:
            raise ValueError("max_items must be >= 1")
        self._items = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __contains__(self, key):
        present = key in self._items
        if present:
            self.hits += 1
            self._items.move_to_end(key)
        else:
            self.misses += 1
        return present

    def __getitem__(self, key):
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def __setitem__(self, key, value):
        if key in self._items:
            self._items.pop(key)
        self._items[key] = value
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
            self.evictions += 1

    def __len__(self):
        return len(self._items)

    def clear(self):
        self._items.clear()

    def stats(self):
        requests = self.hits + self.misses
        return {
            "image_cache_items": len(self),
            "image_cache_max_items": self.max_items,
            "image_cache_hits": self.hits,
            "image_cache_misses": self.misses,
            "image_cache_evictions": self.evictions,
            "image_cache_hit_rate": self.hits / max(requests, 1),
        }


class ImageFeatureCache:
    """Bounded GPU LRU cache for frozen image-encoder outputs."""

    def __init__(self, max_mib=0):
        self.max_bytes = int(float(max_mib) * 1024 * 1024)
        self._items = OrderedDict()
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.deduplicated = 0
        self.evictions = 0

    def __contains__(self, key):
        present = key in self._items
        if present:
            self.hits += 1
            self._items.move_to_end(key)
        else:
            self.misses += 1
        return present

    def __getitem__(self, key):
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def __setitem__(self, key, value):
        if key in self._items:
            previous = self._items.pop(key)
            self.current_bytes -= self._value_bytes(previous)
        self._items[key] = value
        self.current_bytes += self._value_bytes(value)
        while self.max_bytes and self.current_bytes > self.max_bytes:
            _, evicted = self._items.popitem(last=False)
            self.current_bytes -= self._value_bytes(evicted)
            self.evictions += 1

    @staticmethod
    def _value_bytes(value):
        return sum(
            int(tensor.numel() * tensor.element_size())
            for tensor in value
        )

    def __len__(self):
        return len(self._items)

    def clear(self):
        self._items.clear()
        self.current_bytes = 0

    def stats(self):
        requests = self.hits + self.misses + self.deduplicated
        return {
            "image_feature_cache_items": len(self),
            "image_feature_cache_hits": self.hits,
            "image_feature_cache_misses": self.misses,
            "image_feature_cache_deduplicated": self.deduplicated,
            "image_feature_cache_evictions": self.evictions,
            "image_feature_cache_current_mib": self.current_bytes / (1024.0 ** 2),
            "image_feature_cache_max_mib": self.max_bytes / (1024.0 ** 2),
            "image_feature_cache_reuse_rate": (
                self.hits + self.deduplicated
            ) / max(requests, 1),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    episode_index: int
    scene_id: str
    drone_path: str
    annotation_index: int
    target_id: str
    start_view_id: int
    satellite_box: tuple
    drone_point: tuple
    drone_box: tuple
    text: str


class CandidateGainIndex:
    """Lookup dense Oracle candidate gains by the exact ordered policy state."""

    def __init__(self, manifest_path="", source_data_path=None):
        self.rows = {}
        self.gains = None
        self.recorded = None
        self.current_ious = None
        if not manifest_path:
            return
        manifest_path = Path(manifest_path)
        with manifest_path.open("rb") as handle:
            manifest = pickle.load(handle)
        audit_manifest_v3(manifest, manifest_path, data_path=source_data_path)
        gain_file = manifest.get("metadata", {}).get("candidate_gain_file")
        if not gain_file:
            raise ValueError(f"candidate manifest has no gain file: {manifest_path}")
        payload = np.load(manifest_path.parent / gain_file)
        self.gains = payload["gain"]
        self.recorded = payload["recorded"]
        samples = manifest["policy_samples"]
        if len(samples) != self.gains.shape[0]:
            raise ValueError("candidate gains do not align with policy_samples")
        self.current_ious = np.full(self.gains.shape[0], np.nan, dtype=np.float32)
        for row, sample in enumerate(samples):
            target_row = int(sample.get("candidate_target_index", row))
            self.current_ious[target_row] = float(
                sample.get("current_iou", sample.get("iou_before", np.nan))
            )
        for row, sample in enumerate(samples):
            target_row = int(sample.get("candidate_target_index", row))
            key = (sample["target_id"], tuple(int(value) for value in sample["state_view_ids"]))
            if key in self.rows:
                raise ValueError(f"candidate manifest has duplicate target state: {key}")
            self.rows[key] = target_row

    def lookup(self, spec, state_view_ids):
        if self.gains is None:
            return None
        key = (spec.target_id, tuple(int(value) for value in state_view_ids))
        row = self.rows.get(key)
        if row is None or not bool(self.recorded[row]):
            return None
        return self.gains[row]

    def is_best_view(
        self,
        spec,
        state_view_ids,
        action,
        available,
        tolerance=0.0,
        current_iou=None,
        iou_tolerance=0.02,
    ):
        gains = self.lookup(spec, state_view_ids)
        if gains is None:
            return None
        key = (spec.target_id, tuple(int(value) for value in state_view_ids))
        row = self.rows[key]
        cached_iou = float(self.current_ious[row])
        if current_iou is not None and (
            not np.isfinite(cached_iou)
            or abs(cached_iou - float(current_iou)) > float(iou_tolerance)
        ):
            return None
        valid = np.asarray(available, dtype=bool).copy()
        valid[list(state_view_ids)] = False
        valid &= np.isfinite(gains)
        if not valid.any() or not valid[int(action)]:
            return None
        best_gain = float(np.max(gains[valid]))
        return float(gains[int(action)]) >= best_gain - float(tolerance)


class OnlineEpisodeDataset:
    """Scene-disjoint episode seeds with on-demand image batching."""

    def __init__(
        self,
        data_root,
        data_file,
        scene_ids_file="",
        scene_ids_key="train_scene_ids",
        q_imgsz=512,
        re_imgsz=512,
        max_episodes=None,
        prompt_mode="all",
        prompt_seed=11,
    ):
        self.root = str(data_root)
        if not self.root.endswith("/"):
            self.root += "/"
        self.data_file = str(data_file)
        self.q_imgsz = int(q_imgsz)
        self.re_imgsz = int(re_imgsz)
        self.prompt_mode = self._normalize_prompt_mode(prompt_mode)
        self.prompt_seed = int(prompt_seed)
        self.data_lines = np.load(self.root + self.data_file, allow_pickle=True)
        self.view_index = build_view_index(self.data_lines)
        allowed = None
        if scene_ids_file:
            with open(scene_ids_file, "r", encoding="utf-8") as handle:
                allowed = {str(value) for value in json.load(handle)[scene_ids_key]}
            missing = allowed.difference(self.view_index)
            if missing:
                raise ValueError(f"scene IDs absent from {data_file}: {sorted(missing)[:3]}")

        self.specs = []
        for source_row_index, line in enumerate(self.data_lines):
            scene_id = str(line["satellite_image_path"])
            if allowed is not None and scene_id not in allowed:
                continue
            start_view_id = int(self.view_index[scene_id]["path_to_id"][line["drone_image_path"]])
            for annotation_index, annotation in enumerate(line["annotations"]):
                self.specs.append(
                    EpisodeSpec(
                        episode_index=len(self.specs),
                        scene_id=scene_id,
                        drone_path=str(line["drone_image_path"]),
                        annotation_index=int(annotation_index),
                        target_id=make_target_id(self.data_file, source_row_index, annotation_index),
                        start_view_id=start_view_id,
                        satellite_box=tuple(float(v) for v in annotation["satellite_box"]),
                        drone_point=tuple(float(v) for v in annotation["drone_point"]),
                        drone_box=tuple(float(v) for v in annotation["drone_box"]),
                        text=str(annotation.get("drone_sentence", "")),
                    )
                )
                if max_episodes is not None and len(self.specs) >= int(max_episodes):
                    break
            if max_episodes is not None and len(self.specs) >= int(max_episodes):
                break
        if not self.specs:
            raise ValueError("no online RL episodes selected")

    @staticmethod
    def _normalize_prompt_mode(prompt_mode):
        prompt_mode = (prompt_mode or "all").lower()
        if prompt_mode == "click":
            return "point"
        if prompt_mode not in ("point", "box", "text", "all", "random"):
            raise ValueError(
                "prompt_mode must be one of: point, click, box, text, all, random"
            )
        return prompt_mode

    def selected_prompt_modalities(self, spec):
        """Keep random inputs fixed for an episode so rollout and replay match."""
        prompt_mode = getattr(self, "prompt_mode", "all")
        if prompt_mode == "all":
            return {"point", "box", "text"}
        if prompt_mode != "random":
            return {prompt_mode}
        rng = random.Random(f"{getattr(self, 'prompt_seed', 11)}:{spec.target_id}")
        names = ("point", "box", "text")
        return set(rng.sample(names, rng.randint(1, len(names))))

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        return self.specs[index]

    def available_mask(self, spec):
        return np.asarray(self.view_index[spec.scene_id]["available_mask"], dtype=np.float32)

    def path_for_view(self, spec, view_id):
        return self.view_index[spec.scene_id]["id_to_path"][int(view_id)]

    def model_batch(self, spec, state_id_sequences, device, image_cache=None):
        """Build one padded model batch from ordered state sequences."""
        if not state_id_sequences:
            raise ValueError("state_id_sequences cannot be empty")
        return self.model_batch_multi(
            [(spec, sequence) for sequence in state_id_sequences],
            device,
            image_cache=image_cache,
        )

    def model_batch_multi(self, spec_sequence_pairs, device, image_cache=None):
        """Build one model batch whose rows may belong to different prompts."""
        if not spec_sequence_pairs:
            raise ValueError("spec_sequence_pairs cannot be empty")
        image_cache = {} if image_cache is None else image_cache

        def query_image(spec, view_id):
            path = self.path_for_view(spec, view_id)
            key = ("q", path, self.q_imgsz)
            if key not in image_cache:
                image_cache[key] = load_letterboxed_image(
                    self.root, path, [self.q_imgsz, self.q_imgsz]
                )
            return image_cache[key]

        def satellite_image(spec):
            key = ("re", spec.scene_id, self.re_imgsz)
            if key not in image_cache:
                image_cache[key] = load_letterboxed_image(
                    self.root, spec.scene_id, [self.re_imgsz, self.re_imgsz]
                )
            return image_cache[key]

        batch_size = len(spec_sequence_pairs)
        max_views = max(len(sequence) for _, sequence in spec_sequence_pairs)
        first_spec, first_sequence = spec_sequence_pairs[0]
        first = query_image(first_spec, first_sequence[0])
        q_images = np.zeros((batch_size, max_views, *first.shape), dtype=np.float32)
        satellite = np.zeros(
            (batch_size, *satellite_image(first_spec).shape), dtype=np.float32
        )
        visited = np.zeros((batch_size, 54), dtype=np.float32)
        available = np.zeros((batch_size, 54), dtype=np.float32)
        state_lengths = np.zeros(batch_size, dtype=np.int64)
        last_view_ids = np.zeros(batch_size, dtype=np.int64)
        q_xy = np.zeros((batch_size, 1, 2), dtype=np.float32)
        q_box = np.zeros((batch_size, 1, 4), dtype=np.float32)
        gt_box = np.zeros((batch_size, 4), dtype=np.float32)
        texts = []
        q_image_keys = []
        re_image_keys = []
        for row, (spec, sequence) in enumerate(spec_sequence_pairs):
            if not sequence:
                raise ValueError("state ID sequences cannot be empty")
            state_lengths[row] = len(sequence)
            last_view_ids[row] = int(sequence[-1])
            for column, view_id in enumerate(sequence):
                q_images[row, column] = query_image(spec, view_id)
                visited[row, int(view_id)] = 1.0
            row_query_keys = [
                ("q", spec.scene_id, self.path_for_view(spec, view_id), self.q_imgsz)
                for view_id in sequence
            ]
            row_query_keys.extend(
                [("q_padding", self.q_imgsz)] * (max_views - len(sequence))
            )
            q_image_keys.append(row_query_keys)
            satellite[row] = satellite_image(spec)
            re_image_keys.append(("re", spec.scene_id, self.re_imgsz))
            available[row] = self.available_mask(spec)
            selected = self.selected_prompt_modalities(spec)
            q_xy[row, 0] = (
                np.asarray(spec.drone_point, dtype=np.float32)
                if "point" in selected
                else np.asarray((-1.0, -1.0), dtype=np.float32)
            )
            q_box[row, 0] = (
                np.asarray(spec.drone_box, dtype=np.float32)
                if "box" in selected
                else np.asarray((-1.0, -1.0, -1.0, -1.0), dtype=np.float32)
            )
            gt_box[row] = np.asarray(spec.satellite_box, dtype=np.float32)
            texts.append(spec.text if "text" in selected else "")
        return {
            "q_imgs": torch.from_numpy(q_images).to(device),
            "re_imgs": torch.from_numpy(satellite).to(device),
            "q_xys": torch.from_numpy(q_xy).to(device),
            "q_boxes": torch.from_numpy(q_box).to(device),
            "texts": texts,
            "visited": torch.from_numpy(visited).to(device),
            "available": torch.from_numpy(available).to(device),
            "state_lengths": torch.from_numpy(state_lengths).to(device),
            "last_view_ids": torch.from_numpy(last_view_ids).to(device),
            "gt_boxes": torch.from_numpy(gt_box).to(device),
            "q_image_keys": q_image_keys,
            "re_image_keys": re_image_keys,
        }
