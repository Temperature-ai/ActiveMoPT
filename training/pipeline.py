"""Run ActiveMoPT adaptation, Oracle generation, SFT and GRPO."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pickle
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
STAGES = ("adapt", "oracle", "sft", "grpo")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dinov2", "clip", "mopt", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--gpus", default="0,1", help="CUDA_VISIBLE_DEVICES IDs or UUIDs")
    parser.add_argument("--adapt-gpus", type=int, choices=(1, 2, 4), default=1,
                        help="GPU count for localization adaptation (default: 1)")
    parser.add_argument("--oracle-gpus", type=int, choices=(1, 2, 4),
                        help="GPU count for parallel Oracle generation (default: all available GPUs)")
    parser.add_argument("--sft-gpus", type=int, choices=(1, 2, 4),
                        help="GPU count for SFT and its checkpoint selection (default: all available GPUs; global batch 16)")
    parser.add_argument("--grpo-gpus", type=int, choices=(1, 2, 4),
                        help="GPU count for GRPO training and evaluation (default: all available GPUs)")
    parser.add_argument("--adapt-checkpoint", choices=("last", "best_eval"), default="last",
                        help="Adaptation weights used by Oracle, SFT, GRPO and evaluation")
    parser.add_argument("--adapt-selection-metric", choices=("acc25", "acc50", "miou"), default="acc50",
                        help="Metric used to save the best adaptation evaluation checkpoint")
    parser.add_argument("--adapt-eval-max-samples", type=int, default=3000,
                        help="Selection manifest rows evaluated each epoch; -1 uses the complete split")
    parser.add_argument("--adapt-seed", type=int, default=22)
    parser.add_argument("--policy-seed", type=int, default=11)
    parser.add_argument("--adapt-epochs", type=int, default=24)
    parser.add_argument("--sft-epochs", type=int, default=24)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--feature-cache-mib", type=int, default=4096)
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.72)
    parser.add_argument("--grpo-eval-prompt", choices=("all", "random"), default="all")
    parser.add_argument("--sft-selection-metric", choices=("acc25", "acc50", "miou"), default="acc25")
    parser.add_argument("--grpo-selection-metric", choices=("acc25", "acc50", "miou"), default="miou")
    parser.add_argument("--grpo-eval-interval", type=int, default=532)
    parser.add_argument("--selection-file", default="test_MoP.npy",
                        help="Split used for checkpoint selection (default: test_MoP.npy)")
    parser.add_argument("--fixed-sft-epoch", type=int,
                        help="Use a specified SFT epoch instead of selecting by a metric")
    parser.add_argument("--localizer", type=Path, help="Reuse an existing adapted localizer")
    parser.add_argument("--serial-selection-eval", action="store_true", help="Evaluate one target at a time during SFT selection")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def command(args, script, options, *, gpu_ids, distributed=False):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=",".join(gpu_ids),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               ACTIVEMOPT_CUDA_MEMORY_FRACTION=str(args.cuda_memory_fraction),
               MPLCONFIGDIR=str(args.run / "cache" / "matplotlib"),
               OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "4"))
    cmd = [sys.executable, "-B"]
    if distributed:
        cmd += ["-m", "torch.distributed.run", "--standalone",
                "--nproc-per-node", str(len(gpu_ids))]
    cmd += [str(ROOT / script), *map(str, options)]
    print(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(cmd)}", flush=True)
    if not args.dry_run:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def link_checkpoint(source, target, dry_run):
    if dry_run:
        print(f"Checkpoint: {target} -> {source}")
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    target.symlink_to(os.path.relpath(source.absolute(), target.parent.absolute()))


def new_stage(path, dry_run):
    if not dry_run:
        path.mkdir(parents=True, exist_ok=False)


def generate_oracle(args, gpu_ids, shared, localizer, out):
    """Generate independent 25-scene chunks, then merge in dataset order."""
    options = [*shared, "--weights", localizer, "--data_file", "train_MoP.npy",
               "--max_scenarios", 1000000, "--max_policy_steps", 7,
               "--gain_threshold", .015, "--success_iou_threshold", .70,
               "--refine_mode", "adaptor", "--record_candidate_gains",
               "--seed", args.policy_seed]
    parts = args.run / "oracle_chunks"
    split = parts / "scene_chunks.json"
    if args.dry_run:
        print("Oracle: contiguous 25-scene chunks distributed across GPUs; merge in dataset order.")
        command(args, "experiments/oracle_policy_trajectory_manifest.py",
                [*options, "--scene_ids_file", split, "--scene_ids_key", "chunk_000",
                 "--output_dir", parts / "chunk_000"], gpu_ids=gpu_ids[:1])
        command(args, "experiments/merge_oracle_shards.py",
                ["--shards", parts / "chunk_000", "...", "--output_dir", out],
                gpu_ids=gpu_ids[:1])
        return

    counts = {}
    for row in np.load(args.root / "train_MoP.npy", allow_pickle=True):
        scene = str(row["satellite_image_path"])
        counts[scene] = counts.get(scene, 0) + len(row["annotations"])
    if not counts or not sum(counts.values()):
        raise ValueError("Oracle requires annotated training targets")
    scenes = list(counts)
    chunks = [scenes[i:i + 25] for i in range(0, len(scenes), 25)]
    names = [f"chunk_{i:03d}" for i in range(len(chunks))]
    parts.mkdir(exist_ok=False)
    split.write_text(json.dumps(dict(zip(names, chunks)), indent=2) + "\n")

    def worker(rank):
        for i in range(rank, len(chunks), len(gpu_ids)):
            dest = parts / names[i]
            command(args, "experiments/oracle_policy_trajectory_manifest.py",
                    [*options, "--scene_ids_file", split, "--scene_ids_key", names[i],
                     "--output_dir", dest], gpu_ids=[gpu_ids[rank]])
            with (dest / "manifest.pkl").open("rb") as stream:
                manifest = pickle.load(stream)
            records = manifest["records"]
            expected = sum(counts[scene] for scene in chunks[i])
            if (len(records) != expected
                    or len({row["target_id"] for row in records}) != expected
                    or {row["scene_id"] for row in records} != set(chunks[i])
                    or manifest["metadata"]["weights"] != str(localizer)
                    or not (dest / "candidate_gains.npz").is_file()):
                raise ValueError(f"Incomplete Oracle chunk: {names[i]}")

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        for job in [executor.submit(worker, rank) for rank in range(len(gpu_ids))]:
            job.result()
    command(args, "experiments/merge_oracle_shards.py",
            ["--shards", *(parts / name for name in names), "--output_dir", out],
            gpu_ids=gpu_ids[:1])
    with (out / "manifest.pkl").open("rb") as stream:
        manifest = pickle.load(stream)
    records = manifest["records"]
    expected = sum(counts.values())
    if len(records) != expected or len({row["target_id"] for row in records}) != expected:
        raise ValueError("Merged Oracle coverage is incomplete or duplicated")
    print(f"Oracle coverage verified: {expected} targets, {len(manifest['policy_samples'])} states")


def select_sft(args, gpu_ids, shared):
    if args.fixed_sft_epoch is not None:
        return args.run / "sft" / f"ep{args.fixed_sft_epoch:03d}_policy_head.pth"
    eval_root = args.run / "selection" / "sft"
    if args.dry_run:
        print(f"Evaluate all SFT epochs on the selection split; maximize {args.sft_selection_metric}.")
        return args.run / "sft" / "selected_epoch_policy_head.pth"
    data = np.load(args.root / args.selection_file, allow_pickle=True)
    scenes = sorted({row["satellite_image_path"] for row in data})
    expected = sum(len(row["annotations"]) for row in data)
    eval_root.mkdir(parents=True, exist_ok=False)
    shards = eval_root / "scenes.json"
    shards.write_text(json.dumps({f"shard_{i}": scenes[i::len(gpu_ids)]
                                  for i in range(len(gpu_ids))}, indent=2))
    rows = []
    for epoch in range(1, args.sft_epochs + 1):
        checkpoint = args.run / "sft" / f"ep{epoch:03d}_policy_head.pth"
        epoch_dir = eval_root / f"epoch_{epoch:03d}"
        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
            jobs = [executor.submit(
                command, args, "experiments/policy_closed_loop_rollout.py",
                [*shared, "--policy_checkpoint", checkpoint,
                 "--base_weights", args.run / "adapt" / "best.pt", "--data_file", args.selection_file,
                 "--prompt_mode", "all", "--max_views", 7, "--stop_threshold", .5,
                 "--scene_ids_file", shards, "--scene_ids_key", f"shard_{i}",
                 "--cuda_memory_fraction", args.cuda_memory_fraction,
                 "--output_dir", epoch_dir / f"shard_{i}",
                 *(["--serial-eval"] if args.serial_selection_eval else [])], gpu_ids=[gpu])
                for i, gpu in enumerate(gpu_ids) if scenes[i::len(gpu_ids)]]
            for job in jobs:
                job.result()
        episodes = [json.loads(line) for path in epoch_dir.glob("shard_*/episodes.jsonl")
                    for line in path.read_text().splitlines()]
        if len(episodes) != expected or len({row["target_id"] for row in episodes}) != expected:
            raise ValueError("Incomplete or duplicated SFT selection evaluation")
        iou = np.array([row["final_iou"] for row in episodes], dtype=np.float64)
        rows.append(dict(epoch=epoch, checkpoint=str(checkpoint), episodes=expected,
                         acc25=float((iou >= .25).mean()), acc50=float((iou >= .5).mean()),
                         miou=float(iou.mean()), views=float(np.mean([r["views_used"] for r in episodes]))))
        (eval_root / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    best = dict(max(rows, key=lambda row: row[args.sft_selection_metric]),
                selection_metric=args.sft_selection_metric)
    (eval_root / "selected.json").write_text(json.dumps(best, indent=2) + "\n")
    return Path(best["checkpoint"])


def main():
    args = parse_args()
    for name in ("root", "dinov2", "clip", "mopt", "run", "localizer"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if not 0.1 <= args.cuda_memory_fraction <= 1.0:
        raise ValueError("CUDA memory fraction must be in [0.1, 1.0]")
    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",")]
    available = len(gpu_ids)
    if available not in (1, 2, 4) or len(set(gpu_ids)) != available or not all(gpu_ids):
        raise ValueError("Use 1, 2 or 4 distinct GPU IDs")
    if tuple(args.stages) != tuple(stage for stage in STAGES if stage in args.stages):
        raise ValueError("Stages must be distinct and follow adapt, oracle, sft, grpo")
    args.stage_gpu_ids = {}
    for stage in args.stages:
        count = getattr(args, f"{stage}_gpus")
        if count is None:
            count = available
        if count > available:
            raise ValueError(f"{stage}: requested {count} GPUs, but only {available} are available")
        args.stage_gpu_ids[stage] = gpu_ids[:count]
        print(f"{stage} GPUs: {','.join(args.stage_gpu_ids[stage])}", flush=True)
    if args.selection_file not in ("test_MoP.npy", "val_MoP.npy"):
        raise ValueError("Selection requires a MoP-UAV test or validation split")
    if args.fixed_sft_epoch is not None and not 1 <= args.fixed_sft_epoch <= args.sft_epochs:
        raise ValueError("Fixed SFT epoch must be within training budget")
    if args.adapt_eval_max_samples == 0 or args.adapt_eval_max_samples < -1:
        raise ValueError("Adaptation evaluation count must be positive or -1 for the complete split")
    if min(args.adapt_epochs, args.sft_epochs, args.grpo_epochs, args.grpo_eval_interval) < 1:
        raise ValueError("Epochs and evaluation interval must be positive")
    if not args.dry_run:
        for path in (args.root / "train_MoP.npy", args.root / args.selection_file,
                     args.dinov2, args.clip, *([args.mopt] if "adapt" in args.stages else [])):
            if not path.exists():
                raise FileNotFoundError(path)
        args.run.mkdir(parents=True, exist_ok=True)
        config = args.run / ("pipeline_" + "_".join(args.stages) + ".json")
        with config.open("x") as stream:
            json.dump(vars(args), stream, default=str, indent=2)
    shared = ["--data_root", args.root, "--dinov2_path", args.dinov2, "--clip_path", args.clip]
    localizer = args.run / "adapt" / "best.pt"
    if args.localizer:
        if "adapt" in args.stages:
            raise ValueError("Omit adapt when reusing a localizer")
        new_stage(localizer.parent, args.dry_run)
        if args.dry_run:
            print(f"Copy adapted localizer: {args.localizer} -> {localizer}")
        else:
            shutil.copy2(args.localizer, localizer)
    for stage in args.stages:
        out = args.run / stage
        new_stage(out, args.dry_run)
        gpu_ids = args.stage_gpu_ids[stage]
        world = len(gpu_ids)
        if stage == "adapt":
            command(args, "train_adaptor.py",
                    [*shared, "--weights", args.mopt, "--init_weights", "custom",
                     "--distributed", str(world > 1).lower(), "--cuda", "true", "--fp16", "true",
                     "--train_file", "train_MoP.npy", "--val_file", args.selection_file,
                     "--epochs", args.adapt_epochs, "--lr", "5e-5", "--local_batch", 4,
                     "--min_views", 2, "--max_views", 4, "--prompt_mode", "random",
                     "--val", "false", "--eval_best", "true", "--eval_best_modes", 2,
                     "--eval_best_max_samples", args.adapt_eval_max_samples,
                     "--eval_best_metric", args.adapt_selection_metric,
                     "--eval_best_batch_size", 4, "--eval_best_view_plan", out / "view_plan.npy",
                     "--train_new_query_only", "true", "--adaptor_train_scope", "decoder_head",
                     "--aux_loss", "true", "--gain_loss_type", "noharm_rescue",
                     "--loss_soft_gain_weight", 0, "--loss_noharm_weight", 1,
                     "--noharm_eps", 0, "--noharm_margin", 0,
                     "--seed", args.adapt_seed, "--output_dir", out],
                    gpu_ids=gpu_ids, distributed=world > 1)
            checkpoint = "last.pth" if args.adapt_checkpoint == "last" else "best_eval.pth"
            link_checkpoint(out / checkpoint, localizer, args.dry_run)
        elif stage == "oracle":
            generate_oracle(args, gpu_ids, shared, localizer, out)
        elif stage == "sft":
            command(args, "train_policy.py",
                    [*shared, "--weights", localizer, "--train_file", "train_MoP.npy",
                     "--policy_manifests", args.run / "oracle" / "manifest.pkl",
                     "--output_dir", out, "--epochs", args.sft_epochs,
                     "--batch_size", 16 // world, "--workers", args.workers, "--lr", "1e-4",
                     "--weight_decay", "1e-4", "--optimizer", "adamw",
                     "--distributed", str(world > 1).lower(), "--fp16", "true",
                     "--save_period", 1, "--save_last", "true", "--save_best", "false",
                     "--save_full_model", "false", "--stop_training_mode", "single_class",
                     "--policy_arch", "two_head", "--view_loss_weight", 1,
                     "--policy_loss_type", "hard_ce", "--gradient_accumulation_steps", 1,
                     "--policy_state_encoder", "adapter", "--policy_context_features", "localization",
                     "--policy_adapter_dropout", .1, "--policy_train_scope", "heads_only",
                     "--prompt_mode", "random", "--val_prompt_mode", "all",
                     "--seed", args.policy_seed, "--distributed_timeout_seconds", 43200],
                    gpu_ids=gpu_ids, distributed=world > 1)
            link_checkpoint(select_sft(args, gpu_ids, shared), out / "best.pt", args.dry_run)
        else:
            command(args, "RL_Traing/train_grpo.py",
                    [*shared, "--policy_checkpoint", args.run / "sft" / "best.pt",
                     "--base_weights", localizer,
                     "--train_file", "train_MoP.npy", "--train_scene_ids_file", "",
                     "--candidate_manifest", "", "--eval_file", args.selection_file,
                     "--prompt_mode", "random", "--eval_prompt_mode", args.grpo_eval_prompt,
                     "--output_dir", out, "--epochs", args.grpo_epochs,
                     "--num_generations", 32, "--episodes_per_optimizer_step", 32,
                     "--outer_batch_size", 8, "--replay_batch_size", 16,
                     "--max_views", 7, "--temperature", 1, "--learning_rate", "1e-5",
                     "--weight_decay", "1e-4", "--grpo_iterations", 1,
                     "--clip_epsilon", .2, "--kl_beta", .02, "--entropy_coefficient", 0,
                     "--max_grad_norm", 1, "--view_cost", .01, "--center_weight", 3,
                     "--selection_metric", args.grpo_selection_metric,
                     "--center_delta_clip", .05, "--eval_every_steps", args.grpo_eval_interval,
                     "--save_every_steps", args.grpo_eval_interval, "--image_cache_max_items", 170,
                     "--image_feature_cache_mib", args.feature_cache_mib,
                     "--cuda_memory_fraction", args.cuda_memory_fraction, "--seed", args.policy_seed],
                    gpu_ids=gpu_ids, distributed=world > 1)
            link_checkpoint(out / "best_policy_grpo.pth", out / "best.pt", args.dry_run)


if __name__ == "__main__":
    main()
