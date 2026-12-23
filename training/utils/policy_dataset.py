import pickle
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.utils import cvtColor, preprocess_input
from utils.policy_manifest import audit_manifest_v3, index_data_targets


class PolicyTrajectoryDataset:
    def __init__(
        self,
        root_path,
        data_lines,
        manifest_paths,
        input_shape_qimg,
        input_shape_reimg=None,
        prompt_mode="all",
        max_samples=None,
        scene_ids=None,
    ):
        super().__init__()
        self.root_path = root_path if str(root_path).endswith("/") else str(root_path) + "/"
        self.data_lines = data_lines
        self.input_shape_qimg = input_shape_qimg
        self.input_shape_reimg = input_shape_reimg or input_shape_qimg
        self.prompt_mode = self._normalize_prompt_mode(prompt_mode)
        self.targets_by_id = {}

        self.policy_samples = []
        self.candidate_gain_tables = []
        self.has_candidate_gains = False
        self.allowed_scene_ids = None if scene_ids is None else {str(scene_id) for scene_id in scene_ids}
        self.action_space_size = None
        self.stop_action_id = None
        for manifest_path in manifest_paths:
            with open(manifest_path, "rb") as handle:
                manifest = pickle.load(handle)
            metadata = manifest.get("metadata", {})
            data_path = Path(self.root_path) / str(metadata.get("data_file", ""))
            if not data_path.is_file():
                raise ValueError(f"Manifest source data file is unavailable for v3 verification: {data_path}")
            candidate_table = None
            candidate_gain_file = metadata.get("candidate_gain_file")
            if candidate_gain_file:
                candidate_path = Path(manifest_path).parent / candidate_gain_file
                if not candidate_path.is_file():
                    raise ValueError(f"Manifest candidate-gain file is unavailable: {candidate_path}")
                with np.load(candidate_path) as payload:
                    candidate_table = {key: payload[key].copy() for key in payload.files}
                self.has_candidate_gains = True
            audit_manifest_v3(
                manifest,
                manifest_path,
                data_path=data_path,
                candidate_gains=candidate_table,
            )
            table_index = len(self.candidate_gain_tables)
            self.candidate_gain_tables.append(candidate_table)
            target_index = index_data_targets(self.data_lines, metadata["data_file"])
            action_space_size = metadata.get("action_space_size")
            stop_action_id = metadata.get("stop_action_id")
            if action_space_size is None or stop_action_id is None:
                raise ValueError(f"Policy manifest missing action metadata: {manifest_path}")
            if self.action_space_size is None:
                self.action_space_size = int(action_space_size)
                self.stop_action_id = int(stop_action_id)
            elif self.action_space_size != int(action_space_size) or self.stop_action_id != int(stop_action_id):
                raise ValueError("All policy manifests must use the same action space")
            samples = [dict(sample, _candidate_table_index=table_index) for sample in manifest["policy_samples"]]
            if self.allowed_scene_ids is not None:
                samples = [
                    sample for sample in samples
                    if str(sample.get("scene_id", sample["satellite"])) in self.allowed_scene_ids
                ]
            self.policy_samples.extend(samples)
            for target_id in {sample["target_id"] for sample in samples}:
                if target_id not in target_index:
                    raise ValueError(f"Manifest target_id is absent from supplied data lines: {target_id}")
                target = target_index[target_id]
                existing = self.targets_by_id.get(target_id)
                if existing is not None and existing[2:] != target[2:]:
                    raise ValueError(f"target_id maps to inconsistent raw annotations: {target_id}")
                self.targets_by_id[target_id] = target

        if max_samples is not None:
            self.policy_samples = self.policy_samples[:max_samples]
        if len(self.policy_samples) == 0:
            raise ValueError("No policy samples loaded")
        self.environment_terminal_count = sum(
            bool(sample.get("is_environment_terminal", False))
            for sample in self.policy_samples
        )
        self.scene_ids = {
            str(sample.get("scene_id", sample["satellite"]))
            for sample in self.policy_samples
        }

    def __len__(self):
        return len(self.policy_samples)

    def __getitem__(self, index):
        sample = self.policy_samples[index]
        target_id = sample["target_id"]
        main_line, annotation, source_row_index, annotation_index = self.targets_by_id[target_id]
        satellite = main_line["satellite_image_path"]
        if int(sample["source_row_index"]) != source_row_index or int(sample["annotation_index"]) != annotation_index:
            raise ValueError(f"Policy sample raw target mismatch for {target_id}")

        q_imgs = []
        for view_path in sample["state_view_paths"]:
            # Views only contribute pixels. Never use their annotation row to
            # recover the prompt for the target being localized.
            q_imgs.append(self._load_query_image(view_path))

        re_img = self._load_image(satellite, self.input_shape_reimg)

        q_xy = np.expand_dims(np.array(annotation["drone_point"], dtype=np.float32), 0)
        q_box = np.expand_dims(np.array(annotation["drone_box"], dtype=np.float32), 0)
        text = annotation.get("drone_sentence", "")
        q_xy, q_box, text = self._apply_prompt_mode(q_xy, q_box, text)
        state_view_ids = sample.get("state_view_ids")
        if not state_view_ids:
            raise ValueError("Policy sample is missing ordered state_view_ids for policy context features")

        global_view_count = self.stop_action_id
        candidate_gains = np.full(global_view_count, np.nan, dtype=np.float32)
        candidate_recorded = False
        table = self.candidate_gain_tables[int(sample["_candidate_table_index"])]
        if table is not None:
            candidate_row = int(sample.get("candidate_target_index", -1))
            if not 0 <= candidate_row < table["gain"].shape[0]:
                raise ValueError(f"Invalid candidate_target_index for {target_id}: {candidate_row}")
            candidate_gains = np.asarray(table["gain"][candidate_row], dtype=np.float32)
            if candidate_gains.shape != (global_view_count,):
                raise ValueError(
                    f"Candidate gain width {candidate_gains.shape} does not match {global_view_count} views"
                )
            candidate_recorded = bool(table.get("recorded", np.ones(table["gain"].shape[0], dtype=bool))[candidate_row])
        visited_mask = np.asarray(sample["visited"], dtype=bool)
        available_mask = np.asarray(sample["available"], dtype=bool)
        candidate_valid = (
            candidate_recorded
            & np.isfinite(candidate_gains)
            & available_mask
            & ~visited_mask
        )

        return {
            "q_imgs": torch.from_numpy(np.stack(q_imgs, axis=0)).type(torch.FloatTensor),
            "re_img": torch.from_numpy(re_img).type(torch.FloatTensor),
            "q_xys": torch.from_numpy(q_xy).type(torch.FloatTensor),
            "q_boxes": torch.from_numpy(q_box).type(torch.FloatTensor),
            "text": text,
            "visited": torch.tensor(self._global_mask(sample["visited"], "visited"), dtype=torch.float32),
            "available": torch.tensor(self._global_mask(sample["available"], "available"), dtype=torch.float32),
            "target_action": torch.tensor(int(sample["target_action"]), dtype=torch.long),
            "state_length": torch.tensor(len(sample["state_view_paths"]), dtype=torch.long),
            "last_view_id": torch.tensor(int(state_view_ids[-1]), dtype=torch.long),
            "is_stop": bool(sample["is_stop"]),
            "is_environment_terminal": bool(sample.get("is_environment_terminal", False)),
            "candidate_gains": torch.from_numpy(candidate_gains),
            "candidate_valid_mask": torch.from_numpy(candidate_valid),
            "candidate_recorded": candidate_recorded,
            "is_single_success": sample.get("stop_reason") == "single_success",
        }

    def _global_mask(self, values, name):
        values = list(values)
        global_view_count = self.stop_action_id
        if len(values) != global_view_count:
            raise ValueError(
                f"{name} length {len(values)} does not match global view count {global_view_count}"
            )
        return values

    def _load_query_image(self, drone_path):
        return self._load_image(drone_path, self.input_shape_qimg)

    def _load_image(self, image_path, input_shape):
        image = Image.open(self.root_path + image_path)
        image = cvtColor(image)
        iw, ih = image.size
        h, w = input_shape
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)
        dx = (w - nw) // 2
        dy = (h - nh) // 2

        image = image.resize((nw, nh), Image.BICUBIC)
        new_image = Image.new("RGB", (w, h), (128, 128, 128))
        new_image.paste(image, (dx, dy))
        image_data = np.array(new_image, np.float32)
        return np.transpose(preprocess_input(image_data), (2, 0, 1))

    def _normalize_prompt_mode(self, prompt_mode):
        prompt_mode = (prompt_mode or "all").lower()
        if prompt_mode == "click":
            return "point"
        if prompt_mode not in ("point", "box", "text", "all", "random"):
            raise ValueError(
                "prompt_mode must be one of: point, click, box, text, all, random"
            )
        return prompt_mode

    def _apply_prompt_mode(self, q_xy, q_box, text):
        if self.prompt_mode == "all":
            return q_xy, q_box, text
        if self.prompt_mode == "random":
            selected = set(random.sample(("point", "box", "text"), random.randint(1, 3)))
        else:
            selected = {self.prompt_mode}
        if "point" not in selected:
            q_xy = np.expand_dims(np.array([-1, -1], dtype=np.float32), 0)
        if "box" not in selected:
            q_box = np.expand_dims(np.array([-1, -1, -1, -1], dtype=np.float32), 0)
        if "text" not in selected:
            text = ""
        return q_xy, q_box, text


def policy_dataset_collate(batch):
    max_views = max(int(item["state_length"]) for item in batch)
    channels, height, width = batch[0]["q_imgs"].shape[1:]
    q_imgs = torch.zeros((len(batch), max_views, channels, height, width), dtype=torch.float32)
    for item_index, item in enumerate(batch):
        view_count = int(item["state_length"])
        q_imgs[item_index, :view_count] = item["q_imgs"]

    q_xys = torch.stack([item["q_xys"] for item in batch], dim=0)
    q_boxes = torch.stack([item["q_boxes"] for item in batch], dim=0)
    re_imgs = torch.stack([item["re_img"] for item in batch], dim=0)
    texts = [item["text"] for item in batch]
    visited = torch.stack([item["visited"] for item in batch], dim=0)
    available = torch.stack([item["available"] for item in batch], dim=0)
    targets = torch.stack([item["target_action"] for item in batch], dim=0)
    state_lengths = torch.stack([item["state_length"] for item in batch], dim=0)
    last_view_ids = torch.stack([item["last_view_id"] for item in batch], dim=0)
    is_stop = torch.tensor([item["is_stop"] for item in batch], dtype=torch.bool)
    is_environment_terminal = torch.tensor(
        [item["is_environment_terminal"] for item in batch], dtype=torch.bool
    )
    candidate_gains = torch.stack([item["candidate_gains"] for item in batch], dim=0)
    candidate_valid_mask = torch.stack([item["candidate_valid_mask"] for item in batch], dim=0)
    candidate_recorded = torch.tensor([item["candidate_recorded"] for item in batch], dtype=torch.bool)
    is_single_success = torch.tensor([item["is_single_success"] for item in batch], dtype=torch.bool)
    return (
        q_imgs,
        re_imgs,
        q_xys,
        q_boxes,
        texts,
        visited,
        available,
        targets,
        state_lengths,
        last_view_ids,
        is_stop,
        is_environment_terminal,
        candidate_gains,
        candidate_valid_mask,
        candidate_recorded,
        is_single_success,
    )
