"""Command-line interface for ActiveMoPT."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch

from .checkpoints import load_weights
from .data import PROMPTS, GeoDataset, export_manifest
from .evaluation import evaluate
from .model import ActiveMoPT


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for cmd in ("audit", "evaluate"):
        c = commands.add_parser(cmd)
        c.add_argument("--root", type=Path, required=True)
        c.add_argument("--dataset", choices=("activegeo", "mop"), default="activegeo")
        c.add_argument("--prompt", choices=PROMPTS, default="PB")
        if cmd == "audit":
            c.add_argument("--split", choices=("train", "test"), default="test")
            c.add_argument("--export", type=Path)
        else:
            c.add_argument("--device", default="cpu")
            for name in ("dinov2", "clip", "output", "localizer", "policy"):
                c.add_argument("--" + name, type=Path, required=True)
            c.add_argument("--limit", type=int, help="First N targets for smoke tests")
            c.add_argument("--serial-eval", action="store_true", help="Evaluate one target at a time")
            c.add_argument("--seed", type=int, default=11)
    commands.add_parser("train", help="Run the paper-aligned training pipeline")
    return p


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def run(args):
    if args.command == "audit":
        data = GeoDataset(args.root, args.dataset, args.split, args.prompt)
        print(json.dumps(data.audit()))
        if args.export:
            export_manifest(data, args.export)
        return
    if args.limit is not None and args.limit < 1:
        raise ValueError("Limit must be positive")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name in ("episodes.jsonl", "metrics.json", "config.json"):
        if (out / name).exists():
            raise FileExistsError(f"Evaluation output already exists: {out / name}. Choose a new --output directory.")
    data = GeoDataset(args.root, args.dataset, "test", args.prompt, args.device)
    if torch.device(args.device).type == "cuda":
        fraction = os.environ.get("ACTIVEMOPT_CUDA_MEMORY_FRACTION")
        if fraction:
            device = torch.device(args.device)
            torch.cuda.set_per_process_memory_fraction(float(fraction), torch.cuda.current_device() if device.index is None else device.index)
    model = ActiveMoPT(args.dinov2, args.clip)
    load_weights(model, args.localizer, "localizer")
    load_weights(model, args.policy, "policy")
    model.to(args.device).eval()
    if torch.device(args.device).type == "cuda":
        import clip
        clip.model.convert_weights(model.language_encoder.encoder)
    evaluator = evaluate
    if torch.device(args.device).type == "cuda" and not args.serial_eval:
        from .fast_evaluation import evaluate_cached
        evaluator = evaluate_cached
    config = dict(
        vars(args),
        evaluation_backend="serial" if evaluator is evaluate else "scene_cached_batch",
        localizer_sha256=checkpoint_sha256(args.localizer),
        policy_sha256=checkpoint_sha256(args.policy),
    )
    with (out / "config.json").open("x") as stream:
        json.dump(config, stream, indent=2, default=str)
        stream.write("\n")
    metrics = evaluator(model, data, range(len(data))[:args.limit], out / "episodes.jsonl")
    write_json(out / "metrics.json", dict(dataset=args.dataset, prompt=args.prompt, **metrics))
    print(metrics)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        from .training import launch
        launch(sys.argv[2:])
    else:
        run(parser().parse_args())
