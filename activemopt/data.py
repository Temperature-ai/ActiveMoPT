"""One episode per annotation, with all scene views available by ID."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .episodes import Episode

PROMPTS = ("P", "B", "L", "PB", "PL", "BL", "PBL")


def read_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    ratio = 512 / max(image.size)
    w, h = [int(n * ratio) for n in image.size]
    canvas = Image.new("RGB", (512, 512), (128, 128, 128))
    canvas.paste(
        image.resize((w, h), Image.Resampling.BICUBIC), ((512 - w) // 2, (512 - h) // 2)
    )
    pixels = np.array(canvas, dtype=np.float32) / 255
    pixels -= np.array([0.485, 0.456, 0.406])
    pixels /= np.array([0.229, 0.224, 0.225])
    return torch.from_numpy(pixels.transpose(2, 0, 1)).contiguous()


class Views(Mapping):
    """Decode only acquired views, keeping a single episode's images on CPU."""

    def __init__(self, paths, device):
        self.paths = paths
        self.device = device
        self.cache = {}

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)

    def __contains__(self, key):
        return key in self.paths

    def __getitem__(self, key):
        if key not in self.cache:
            self.cache[key] = read_image(self.paths[key])
        return self.cache[key].to(self.device)


def rows(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    elif path.suffix == ".npy":
        # Only use trusted local object arrays. Public manifests use JSONL.
        yield from np.load(path, allow_pickle=True)
    else:
        raise ValueError("Expected .jsonl or trusted .npy annotations")


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative image path: {name}")
    return path


class GeoDataset(Dataset):
    def __init__(
        self, root, dataset="activegeo", split="test", prompt="PB", device="cpu"
    ):
        root = Path(root)
        if (
            dataset not in ("activegeo", "mop")
            or split not in ("train", "test")
            or prompt not in PROMPTS
        ):
            raise ValueError("Invalid dataset, split or prompt")
        if dataset == "activegeo" and (split != "test" or "L" in prompt):
            raise ValueError("ActiveGeo-858 is test-only and supports P, B and PB")
        self.device = device
        self.prompt = prompt
        self.root = root
        names = (
            ["ActiveGeo-858.jsonl", "ActiveGeo-858.npy", "ActiveMoptBench.npy"]
            if dataset == "activegeo"
            else [f"{split}_MoP.jsonl", f"{split}_MoP.npy"]
        )
        self.path = next((root / n for n in names if (root / n).is_file()), None)
        if self.path is None:
            raise FileNotFoundError(f"Expected {names} in {root}")
        self.scenes = defaultdict(dict)
        self.samples = []
        counts = Counter()
        for i, row in enumerate(rows(self.path)):
            scene = row["satellite_image_path"]
            relative(scene)
            path = relative(row["drone_image_path"])
            match = re.fullmatch(r"image-(\d+)\.(?:jpe?g|png)", path.name, re.I)
            if not match or not 1 <= int(match[1]) <= 54:
                raise ValueError(f"Invalid view filename {path}")
            view = int(match[1]) - 1
            if self.scenes[scene].setdefault(view, root / path) != root / path:
                raise ValueError(f"Conflicting view {view} in {scene}")
            for j, a in enumerate(row["annotations"]):
                for field, size in (
                    ("satellite_box", 4),
                    ("drone_point", 2),
                    ("drone_box", 4),
                ):
                    values = np.asarray(a[field], dtype=float)
                    if values.shape != (size,) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {field} at row {i}")
                self.samples.append((f"{i}:{j}", scene, view, a))
                counts[scene] += 1
        if not self.samples:
            raise ValueError("No target annotations")
        if dataset == "activegeo" and (
            len(self.scenes) != 858
            or any(counts[s] != 2 or len(v) != 54 for s, v in self.scenes.items())
        ):
            raise ValueError("Expected 858 scenes with 54 views and two targets each")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        key, scene, first, a = self.samples[index]

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=self.device)

        episode = Episode(
            Views(self.scenes[scene], self.device),
            first,
            read_image(self.root / scene).to(self.device),
            a.get("drone_sentence", "") if "L" in self.prompt else "",
            tensor(a["drone_point"] if "P" in self.prompt else [-1] * 2),
            tensor(a["drone_box"] if "B" in self.prompt else [-1] * 4),
        )
        return key, episode, tensor(a["satellite_box"])

    def audit(self):
        files = {self.root / s for s in self.scenes}
        files.update(p for views in self.scenes.values() for p in views.values())
        for path in sorted(files):
            if not path.is_file():
                raise FileNotFoundError(path)
        return dict(scenes=len(self.scenes), episodes=len(self), images=len(files))


def export_manifest(data, output):
    """Preserve original row and annotation order without copying images."""
    with Path(output).open("x", encoding="utf8") as f:
        for row in rows(data.path):
            print(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=lambda x: x.tolist(),
                ),
                file=f,
            )
