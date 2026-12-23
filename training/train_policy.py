import argparse
import datetime
import json
import os
import pickle
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader

from LAM.LAM import LAM
from utils.policy_dataset import PolicyTrajectoryDataset, policy_dataset_collate
from utils.policy_manifest import audit_manifest_v3
from utils.checkpoint_paths import checkpoint_reference
from utils.policy_training import (
    POLICY_PATH_TRUNK_PREFIXES,
    dense_gain_policy_losses,
    freeze_policy_heads,
    mask_invalid_view_logits,
    mask_visited_logits,
    policy_head_prefixes,
    policy_loss_mask,
    policy_optimizer_param_groups,
    two_head_action_predictions,
    two_head_policy_losses,
)
from utils.training_mv_helpers import load_matching_weights, write_command, write_config, write_loaded_keys
from utils.utils import seed_everything, worker_init_fn

PROJECT_ROOT = Path(__file__).resolve().parent


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_manifest_paths(value):
    paths = []
    for part in value.replace(",", " ").split():
        if part:
            paths.append(part)
    if not paths:
        raise argparse.ArgumentTypeError("--policy_manifests must contain at least one path")
    return paths


def load_scene_ids(path, key):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if key not in payload or not isinstance(payload[key], list):
        raise ValueError(f"Scene split {path} has no list named {key}")
    scene_ids = [str(scene_id) for scene_id in payload[key]]
    if not scene_ids:
        raise ValueError(f"Scene split {path}:{key} is empty")
    return scene_ids


def preflight_policy_manifests(manifest_paths, source_data_path):
    """Reject contaminated manifests before allocating DDP workers or a model."""
    for manifest_path in manifest_paths:
        with open(manifest_path, "rb") as handle:
            manifest = pickle.load(handle)
        audit_manifest_v3(manifest, manifest_path, data_path=source_data_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train frozen-backbone policy action head")
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--weights", default=str(PROJECT_ROOT.parent / "outputs/activemopt/adapt/best.pt"), type=str)
    parser.add_argument("--dinov2_path", default=str(PROJECT_ROOT / "assets/models/dinov2-base"), type=str)
    parser.add_argument("--clip_path", default=str(PROJECT_ROOT / "assets/clip/ViT-L-14.pt"), type=str)
    parser.add_argument("--data_root", default="/path/to/", type=str)
    parser.add_argument("--train_file", default="train_MoP.npy", type=str)
    parser.add_argument("--policy_manifests", required=True, type=parse_manifest_paths)
    parser.add_argument("--scene_ids_file", default="", type=str)
    parser.add_argument("--scene_ids_key", default="train_scene_ids", type=str)
    parser.add_argument("--val_scene_ids_file", default="", type=str)
    parser.add_argument("--val_scene_ids_key", default="val_scene_ids", type=str)
    parser.add_argument("--val_max_samples", default=None, type=int, help="optional held-out policy-state logging cap")
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "outputs/sft"), type=str)
    parser.add_argument("--re_imgsz", default=512, type=int)
    parser.add_argument("--q_imgsz", default=512, type=int)
    parser.add_argument("--backbone", default="dino", type=str)
    parser.add_argument("--embed_dim", default=256, type=int)
    parser.add_argument(
        "--prompt_mode",
        default="all",
        choices=["point", "click", "box", "text", "all", "random"],
        help="input modalities for SFT training; random samples a non-empty subset per sample",
    )
    parser.add_argument(
        "--val_prompt_mode",
        default="all",
        choices=["point", "click", "box", "text", "all", "random"],
        help="input modalities for held-out SFT metrics; all keeps the comparison stable",
    )
    parser.add_argument("--epochs", default=12, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "adam", "sgd"])
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--save_period", default=1, type=int)
    parser.add_argument("--save_last", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--save_best", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--save_full_model", default=False, type=str2bool, nargs="?", const=True)
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--cuda", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--distributed", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--fp16", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument(
        "--policy_arch",
        default="single_head",
        choices=["single_head", "two_head"],
        help="single_head uses the legacy 55-way CE; two_head separates STOP from view selection",
    )
    parser.add_argument("--view_loss_weight", default=1.0, type=float)
    parser.add_argument(
        "--policy_loss_type",
        default="hard_ce",
        choices=["hard_ce", "gain_regression", "gain_ranking", "gain_ranking_stop"],
        help="controlled SFT objective for the two-head policy",
    )
    parser.add_argument("--ranking_weight", default=0.5, type=float)
    parser.add_argument("--gain_temperature", default=0.05, type=float)
    parser.add_argument("--stop_gain_threshold", default=0.015, type=float)
    parser.add_argument(
        "--gradient_accumulation_steps",
        default=1,
        type=int,
        help="micro-batches per optimizer step; use 4 for effective batch 16 on one GPU with batch 4",
    )
    parser.add_argument("--stop_threshold", default=0.5, type=float)
    parser.add_argument(
        "--policy_state_encoder",
        default="legacy_sum",
        choices=["legacy_sum", "adapter"],
        help="adapter detaches frozen localization state before policy-only fusion",
    )
    parser.add_argument(
        "--policy_context_features",
        default="none",
        choices=["none", "localization"],
        help="localization adds frozen box/confidence/step/last-view/history-delta context",
    )
    parser.add_argument("--policy_adapter_dropout", default=0.1, type=float)
    parser.add_argument(
        "--policy_train_scope",
        default="heads_only",
        choices=["heads_only", "policy_path"],
        help="heads_only freezes the localization path; policy_path unfreezes active non-encoder policy modules",
    )
    parser.add_argument("--trunk_lr", default=1e-5, type=float)
    parser.add_argument(
        "--stop_training_mode",
        default="single_class",
        choices=["single_class", "policy_only"],
        help="single_class supervises all STOP records; policy_only excludes environment terminals",
    )
    parser.add_argument("--max_samples", default=None, type=int, help="optional smoke cap")
    parser.add_argument("--resume", default="", type=str, help="resume an epoch checkpoint including optimizer state")
    parser.add_argument(
        "--epoch_end_script",
        default="",
        type=str,
        help="optional shell script run by rank 0 after each epoch checkpoint is durable",
    )
    parser.add_argument(
        "--distributed_timeout_seconds",
        default=7200,
        type=int,
        help="DDP collective timeout; increase when epoch-end evaluation blocks other ranks",
    )
    return parser.parse_args()


def reduce_sum(value, device, distributed):
    tensor = torch.tensor(float(value), device=device)
    if distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


class DistributedEvalSampler(torch.utils.data.Sampler):
    """Partition validation rows exactly once; unlike DistributedSampler it never pads."""

    def __init__(self, dataset, rank, world_size):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return max(0, (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size)


def policy_checkpoint(model, args, epoch, metrics, optimizer=None, scaler=None, best_score=None):
    prefixes = policy_head_prefixes(
        args.policy_arch,
        args.policy_state_encoder,
        args.policy_context_features,
    )
    if args.policy_train_scope == "policy_path":
        prefixes = prefixes + POLICY_PATH_TRUNK_PREFIXES
    policy_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key.startswith(prefixes)
    }
    payload = {
        "policy_state_dict": policy_state,
        "base_weights": checkpoint_reference(args.weights, args.output_dir),
        "policy_manifests": [checkpoint_reference(path, args.output_dir) for path in args.policy_manifests],
        "train_file": args.train_file,
        "scene_ids_file": checkpoint_reference(args.scene_ids_file, args.output_dir),
        "scene_ids_key": args.scene_ids_key,
        "policy_arch": args.policy_arch,
        "view_loss_weight": args.view_loss_weight,
        "policy_loss_type": args.policy_loss_type,
        "ranking_weight": args.ranking_weight,
        "gain_temperature": args.gain_temperature,
        "stop_gain_threshold": args.stop_gain_threshold,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "stop_threshold": args.stop_threshold,
        "policy_train_scope": args.policy_train_scope,
        "policy_state_encoder": args.policy_state_encoder,
        "policy_context_features": args.policy_context_features,
        "policy_adapter_dropout": args.policy_adapter_dropout,
        "head_lr": args.lr,
        "trunk_lr": args.trunk_lr,
        "epoch": epoch,
        "metrics": metrics,
        "best_score": best_score,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if args.save_full_model:
        payload["model_state_dict"] = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }
    return payload


def run_epoch_end_script(script_path, checkpoint_path, epoch, output_dir, stage="sft"):
    """Run a durable external epoch evaluator with an explicit artifact contract."""
    if not script_path:
        return
    script_path = Path(script_path).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"epoch-end script not found: {script_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"epoch checkpoint not found: {checkpoint_path}")
    env = os.environ.copy()
    env.update(
        {
            "EPOCH_END_STAGE": str(stage),
            "EPOCH_END_EPOCH": str(int(epoch)),
            "EPOCH_END_CHECKPOINT": str(checkpoint_path),
            "EPOCH_END_TRAIN_OUTPUT_DIR": str(Path(output_dir).resolve()),
        }
    )
    subprocess.run(["bash", str(script_path)], cwd=PROJECT_ROOT, env=env, check=True)


@torch.no_grad()
def evaluate_policy_states(model, loader, dataset, args, device):
    """Log held-out policy-state quality without using it to select checkpoints."""
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()
    loss_sum = action_correct = action_total = view_correct = view_total = predicted_stop = samples = 0.0
    gain_abs_error_sum = valid_candidate_total = regret_sum = regret_count = 0.0
    positive_selected = ranking_correct = dense_row_total = false_stop_gain = redundant_continue = 0.0
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    for batch in loader:
        (
            q_imgs, re_imgs, q_xys, q_boxes, texts, visited, available, targets,
            state_lengths, last_view_ids, is_stop, is_environment_terminal,
            candidate_gains, candidate_valid_mask, candidate_recorded, is_single_success,
        ) = batch
        q_imgs = q_imgs.to(device, non_blocking=True)
        re_imgs = re_imgs.to(device, non_blocking=True)
        q_xys = q_xys.to(device, non_blocking=True)
        q_boxes = q_boxes.to(device, non_blocking=True)
        visited = visited.to(device, non_blocking=True)
        available = available.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        state_lengths = state_lengths.to(device, non_blocking=True)
        last_view_ids = last_view_ids.to(device, non_blocking=True)
        is_stop = is_stop.to(device, non_blocking=True)
        is_environment_terminal = is_environment_terminal.to(device, non_blocking=True)
        candidate_gains = candidate_gains.to(device, non_blocking=True)
        candidate_valid_mask = candidate_valid_mask.to(device, non_blocking=True)
        is_single_success = is_single_success.to(device, non_blocking=True)
        outputs = model(
            q_imgs, re_imgs, q_xys, q_boxes, texts,
            policy_visited=visited,
            policy_state_lengths=state_lengths,
            policy_last_view_ids=last_view_ids,
        )
        if args.policy_arch == "two_head":
            stop_logits = outputs["policy_stop_logits"][:, 0]
            view_logits = mask_invalid_view_logits(outputs["policy_view_logits"], visited, available)
            if args.policy_loss_type == "hard_ce":
                loss_parts = two_head_policy_losses(
                    stop_logits, view_logits, targets, is_stop, is_environment_terminal,
                    view_loss_weight=args.view_loss_weight,
                )
            else:
                loss_parts = dense_gain_policy_losses(
                    stop_logits,
                    view_logits,
                    candidate_gains,
                    candidate_valid_mask,
                    is_stop,
                    is_environment_terminal,
                    is_single_success,
                    include_ranking=args.policy_loss_type in ("gain_ranking", "gain_ranking_stop"),
                    gain_derived_stop=args.policy_loss_type == "gain_ranking_stop",
                    ranking_weight=args.ranking_weight,
                    temperature=args.gain_temperature,
                    stop_gain_threshold=args.stop_gain_threshold,
                    view_loss_weight=args.view_loss_weight,
                )
                valid_count = int(loss_parts["valid_candidate_count"].item())
                row_mask = loss_parts["view_learn_mask"]
                row_count = int(row_mask.sum().item())
                gain_abs_error_sum += float(loss_parts["gain_mae"].item()) * valid_count
                valid_candidate_total += valid_count
                if row_count:
                    regret_sum += float(loss_parts["candidate_regret"][row_mask].sum().item())
                    regret_count += row_count
                    positive_selected += int((loss_parts["selected_gain"][row_mask] > 0).sum().item())
                    ranking_correct += int(loss_parts["ranking_correct"][row_mask].sum().item())
                    dense_row_total += row_count
            learn_count = int(loss_parts["stop_learn_mask"].sum().item())
            loss_sum += float(loss_parts["loss"].item()) * learn_count
            actions, stop_predictions, view_predictions = two_head_action_predictions(
                stop_logits, view_logits, visited, available, dataset.stop_action_id,
                stop_threshold=args.stop_threshold,
            )
            policy_mask = ~is_environment_terminal
            action_correct += int(actions[policy_mask].eq(targets[policy_mask]).sum().item())
            action_total += int(policy_mask.sum().item())
            view_mask = ~is_stop
            view_correct += int(view_predictions[view_mask].eq(targets[view_mask]).sum().item())
            view_total += int(view_mask.sum().item())
            predicted_stop += int(stop_predictions.sum().item())
            if args.policy_loss_type != "hard_ce":
                gain_rows = loss_parts["view_learn_mask"]
                best_gain = loss_parts["best_gain"]
                false_stop_gain += int((stop_predictions & gain_rows & (best_gain > args.stop_gain_threshold)).sum().item())
                redundant_continue += int((~stop_predictions & gain_rows & (best_gain <= args.stop_gain_threshold)).sum().item())
        else:
            logits = mask_visited_logits(outputs["policy_logits"], visited, available)
            learn_mask = policy_loss_mask(is_environment_terminal, args.stop_training_mode)
            per_sample_loss = criterion(logits, targets)
            learn_count = int(learn_mask.sum().item())
            loss_sum += float((per_sample_loss * learn_mask).sum().item())
            actions = logits.argmax(dim=1)
            action_correct += int(actions[learn_mask].eq(targets[learn_mask]).sum().item())
            action_total += learn_count
            view_mask = ~is_stop
            view_correct += int(actions[view_mask].eq(targets[view_mask]).sum().item())
            view_total += int(view_mask.sum().item())
            predicted_stop += int(actions.eq(dataset.stop_action_id).sum().item())
        samples += int(targets.numel())
    values = [
        loss_sum, action_correct, action_total, view_correct, view_total, predicted_stop, samples,
        gain_abs_error_sum, valid_candidate_total, regret_sum, regret_count, positive_selected,
        ranking_correct, dense_row_total, false_stop_gain, redundant_continue,
    ]
    values = [reduce_sum(value, device, args.distributed) for value in values]
    (
        loss_sum, action_correct, action_total, view_correct, view_total, predicted_stop, samples,
        gain_abs_error_sum, valid_candidate_total, regret_sum, regret_count, positive_selected,
        ranking_correct, dense_row_total, false_stop_gain, redundant_continue,
    ) = values
    return {
        "loss": loss_sum / max(action_total, 1),
        "action_acc": action_correct / max(action_total, 1),
        "view_top1": view_correct / max(view_total, 1),
        "pred_stop_rate": predicted_stop / max(samples, 1),
        "samples": samples,
        "gain_mae": gain_abs_error_sum / max(valid_candidate_total, 1),
        "candidate_regret": regret_sum / max(regret_count, 1),
        "positive_gain_precision": positive_selected / max(dense_row_total, 1),
        "ranking_top1": ranking_correct / max(dense_row_total, 1),
        "false_stop_gain_rate": false_stop_gain / max(dense_row_total, 1),
        "redundant_continue_rate": redundant_continue / max(dense_row_total, 1),
        "dense_rows": dense_row_total,
    }


def main():
    args = parse_args()
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient_accumulation_steps must be >= 1")
    if args.policy_loss_type != "hard_ce" and args.policy_arch != "two_head":
        raise ValueError("dense gain objectives require --policy_arch two_head")
    seed_everything(args.seed)
    args.data_root = args.data_root if args.data_root.endswith(os.sep) else args.data_root + os.sep
    train_path = os.path.join(args.data_root, args.train_file)
    preflight_policy_manifests(args.policy_manifests, train_path)

    if args.distributed:
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(seconds=args.distributed_timeout_seconds),
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = dist.get_world_size()
        device = torch.device("cuda", local_rank)
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device.index)
        fraction = os.environ.get("ACTIVEMOPT_CUDA_MEMORY_FRACTION")
        if fraction:
            torch.cuda.set_per_process_memory_fraction(float(fraction), torch.cuda.current_device() if device.index is None else device.index)

    train_lines = np.load(train_path, allow_pickle=True)
    train_scene_ids = load_scene_ids(args.scene_ids_file, args.scene_ids_key)
    val_scene_ids = load_scene_ids(args.val_scene_ids_file, args.val_scene_ids_key)
    if train_scene_ids is not None and val_scene_ids is not None:
        overlap = set(train_scene_ids).intersection(val_scene_ids)
        if overlap:
            raise ValueError(f"Train/val scene splits overlap: {sorted(overlap)[:3]}")
    dataset = PolicyTrajectoryDataset(
        args.data_root,
        train_lines,
        args.policy_manifests,
        [args.q_imgsz, args.q_imgsz],
        input_shape_reimg=[args.re_imgsz, args.re_imgsz],
        prompt_mode=args.prompt_mode,
        max_samples=args.max_samples,
        scene_ids=train_scene_ids,
    )
    if args.policy_loss_type != "hard_ce" and not dataset.has_candidate_gains:
        raise ValueError("dense gain objectives require a Manifest v3 candidate_gains.npz")
    val_dataset = None
    if val_scene_ids is not None:
        val_dataset = PolicyTrajectoryDataset(
            args.data_root, train_lines, args.policy_manifests,
            [args.q_imgsz, args.q_imgsz], input_shape_reimg=[args.re_imgsz, args.re_imgsz],
            prompt_mode=args.val_prompt_mode, scene_ids=val_scene_ids, max_samples=args.val_max_samples,
        )

    model = LAM(
        args.backbone,
        "sine",
        256,
        args.embed_dim,
        1,
        100,
        [args.q_imgsz, args.q_imgsz],
        device,
        False,
        False,
        False,
        dinov2_path=args.dinov2_path,
        clip_path=args.clip_path,
        policy_action_space_size=dataset.action_space_size,
        policy_state_encoder=args.policy_state_encoder,
        policy_context_features=args.policy_context_features,
        policy_adapter_dropout=args.policy_adapter_dropout,
    )
    load_key, no_load_key, init_report = load_matching_weights(
        model,
        args.weights,
        device,
        init_query_from_transformer=True,
    )
    freeze_stats = freeze_policy_heads(
        model,
        args.policy_arch,
        train_scope=args.policy_train_scope,
        policy_state_encoder=args.policy_state_encoder,
        policy_context_features=args.policy_context_features,
    )
    resume_payload = None
    start_epoch = 0
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=device, weights_only=False)
        if "policy_state_dict" not in resume_payload:
            raise ValueError("--resume checkpoint has no policy_state_dict")
        if resume_payload.get("policy_arch") != args.policy_arch:
            raise ValueError("--resume policy_arch does not match the current run")
        model.load_state_dict(resume_payload["policy_state_dict"], strict=False)
        start_epoch = int(resume_payload.get("epoch", 0))
        if start_epoch >= args.epochs:
            raise ValueError(f"resume epoch {start_epoch} is already >= target epochs {args.epochs}")
    model.to(device)
    model.freeze_bn()

    if args.distributed:
        model_train = torch.nn.parallel.DistributedDataParallel(
            model.cuda(local_rank),
            device_ids=[local_rank],
            find_unused_parameters=args.policy_train_scope == "policy_path",
        )
    else:
        model_train = model.to(device)
        cudnn.benchmark = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_groups = policy_optimizer_param_groups(
        model,
        head_lr=args.lr,
        trunk_lr=args.trunk_lr,
    )
    if args.optimizer == "adamw":
        optimizer = optim.AdamW(optimizer_groups, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adam":
        optimizer = optim.Adam(optimizer_groups, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            optimizer_groups,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    if resume_payload is not None:
        if "optimizer_state_dict" not in resume_payload:
            raise ValueError("--resume checkpoint has no optimizer_state_dict")
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        if "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])

    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True) if args.distributed else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=policy_dataset_collate,
        sampler=sampler,
        worker_init_fn=partial(worker_init_fn, rank=rank, seed=args.seed),
    )
    val_sampler = DistributedEvalSampler(val_dataset, rank, world_size) if args.distributed and val_dataset else None
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
            pin_memory=True, drop_last=False, collate_fn=policy_dataset_collate, sampler=val_sampler,
            worker_init_fn=partial(worker_init_fn, rank=rank, seed=args.seed),
        )

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        debug_dir = os.path.join(Path(args.output_dir).parent, "debug")
        os.makedirs(debug_dir, exist_ok=True)
        write_command(args.output_dir)
        write_config(
            args.output_dir,
            args,
            freeze_stats,
            extra={
                "stage": "policy_oracle_imitation_frozen_head",
                "train_data_path": train_path,
                "num_policy_samples": len(dataset),
                "train_scene_count": len(dataset.scene_ids),
                "scene_ids_file": args.scene_ids_file,
                "scene_ids_key": args.scene_ids_key if args.scene_ids_file else "",
                "val_scene_ids_file": args.val_scene_ids_file,
                "val_scene_ids_key": args.val_scene_ids_key if args.val_scene_ids_file else "",
                "val_policy_samples": len(val_dataset) if val_dataset is not None else 0,
                "val_scene_count": len(val_dataset.scene_ids) if val_dataset is not None else 0,
                "val_max_samples": args.val_max_samples,
                "action_space_size": dataset.action_space_size,
                "stop_action_id": dataset.stop_action_id,
                "environment_terminal_samples": dataset.environment_terminal_count,
                "stop_training_mode": args.stop_training_mode,
                "policy_arch": args.policy_arch,
                "view_loss_weight": args.view_loss_weight,
                "policy_loss_type": args.policy_loss_type,
                "ranking_weight": args.ranking_weight,
                "gain_temperature": args.gain_temperature,
                "stop_gain_threshold": args.stop_gain_threshold,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_batch_size": args.batch_size * args.gradient_accumulation_steps * world_size,
                "stop_threshold": args.stop_threshold,
                "policy_train_scope": args.policy_train_scope,
                "policy_state_encoder": args.policy_state_encoder,
                "policy_context_features": args.policy_context_features,
                "policy_adapter_dropout": args.policy_adapter_dropout,
                "head_lr": args.lr,
                "trunk_lr": args.trunk_lr,
            },
        )
        write_loaded_keys(
            debug_dir,
            "policy_oracle_imitation_frozen_head",
            args.weights,
            load_key,
            no_load_key,
            extra={"init_report": init_report},
        )
        train_metrics_path = os.path.join(args.output_dir, "policy_train_metrics.txt")
        if not args.resume or not os.path.isfile(train_metrics_path):
            with open(train_metrics_path, "w") as handle:
                if args.policy_arch == "two_head":
                    handle.write(
                        "epoch\tloss\tstop_loss\tview_loss\taction_acc\tstop_balanced_acc\tstop_f1\t"
                        "pred_stop_rate\tfalse_stop_rate\tview_top1\tview_top3\tselection_score\t"
                        "gain_loss\tranking_loss\tgain_mae\tcandidate_regret\tpositive_gain_precision\t"
                        "ranking_top1\tfalse_stop_gain_rate\tredundant_continue_rate\tdense_rows\t"
                        "environment_terminal_samples\thead_lr\ttrunk_lr\n"
                    )
                else:
                    handle.write(
                        "epoch\tloss\tacc\tpolicy_stop_acc\tview_acc\t"
                        "environment_terminal_samples\tskipped_environment_terminal_samples\thead_lr\ttrunk_lr\n"
                    )
        if val_dataset is not None:
            val_metrics_path = os.path.join(args.output_dir, "policy_val_state_metrics.txt")
            if not args.resume or not os.path.isfile(val_metrics_path):
                with open(val_metrics_path, "w") as handle:
                    handle.write(
                        "epoch\tloss\taction_acc\tview_top1\tpred_stop_rate\tgain_mae\t"
                        "candidate_regret\tpositive_gain_precision\tranking_top1\tfalse_stop_gain_rate\t"
                        "redundant_continue_rate\tdense_rows\tsamples\n"
                    )
        print(
            f"[PolicyTrain] samples={len(dataset)} action_space={dataset.action_space_size} "
            f"trainable={freeze_stats['trainable_params'] / 1e6:.3f}M/"
            f"{freeze_stats['total_params'] / 1e6:.3f}M",
            flush=True,
        )

    best_score = (
        float(resume_payload.get("best_score", -1.0))
        if resume_payload is not None and resume_payload.get("best_score") is not None
        else -1.0
    )
    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        raw_model = model_train.module if hasattr(model_train, "module") else model_train
        raw_model.eval()
        raw_model.policy_visited_proj.train()
        if args.policy_arch == "two_head":
            raw_model.policy_stop_head.train()
            raw_model.policy_view_head.train()
        else:
            raw_model.policy_action_head.train()
        if args.policy_state_encoder == "adapter":
            raw_model.policy_query_norm.train()
            raw_model.policy_sat_norm.train()
            raw_model.policy_query_proj.train()
            raw_model.policy_sat_proj.train()
            raw_model.policy_fusion.train()
            if args.policy_context_features == "localization":
                raw_model.policy_context_norm.train()
                raw_model.policy_context_proj.train()
                raw_model.policy_last_view_embed.train()
        if args.policy_train_scope == "policy_path":
            raw_model.input_proj.train()
            raw_model.transform_query.train()
            raw_model.transform_new_query.train()
            raw_model.transformer.train()
            raw_model.freeze_bn()

        loss_sum = 0.0
        loss_count = 0
        stop_loss_sum = 0.0
        stop_loss_count = 0
        view_loss_sum = 0.0
        view_loss_count = 0
        gain_loss_sum = 0.0
        gain_loss_count = 0
        ranking_loss_sum = 0.0
        ranking_loss_count = 0
        gain_abs_error_sum = 0.0
        regret_sum = 0.0
        dense_row_sum = 0
        positive_selected_sum = 0
        ranking_correct_sum = 0
        false_stop_gain_sum = 0
        redundant_continue_sum = 0
        correct_sum = 0
        total_sum = 0
        policy_stop_correct_sum = 0
        policy_stop_total_sum = 0
        view_correct_sum = 0
        view_top3_correct_sum = 0
        view_total_sum = 0
        stop_tp_sum = 0
        stop_tn_sum = 0
        stop_fp_sum = 0
        stop_fn_sum = 0
        environment_terminal_sum = 0
        skipped_environment_terminal_sum = 0

        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            (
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
            ) = batch
            q_imgs = q_imgs.to(device, non_blocking=True)
            re_imgs = re_imgs.to(device, non_blocking=True)
            q_xys = q_xys.to(device, non_blocking=True)
            q_boxes = q_boxes.to(device, non_blocking=True)
            visited = visited.to(device, non_blocking=True)
            available = available.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            state_lengths = state_lengths.to(device, non_blocking=True)
            last_view_ids = last_view_ids.to(device, non_blocking=True)
            is_stop = is_stop.to(device, non_blocking=True)
            is_environment_terminal = is_environment_terminal.to(device, non_blocking=True)
            candidate_gains = candidate_gains.to(device, non_blocking=True)
            candidate_valid_mask = candidate_valid_mask.to(device, non_blocking=True)
            is_single_success = is_single_success.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.fp16 and device.type == "cuda"):
                outputs = model_train(
                    q_imgs,
                    re_imgs,
                    q_xys,
                    q_boxes,
                    texts,
                    policy_visited=visited,
                    policy_state_lengths=state_lengths,
                    policy_last_view_ids=last_view_ids,
                )
                if args.policy_arch == "two_head":
                    stop_logits = outputs["policy_stop_logits"][:, 0]
                    view_logits = mask_invalid_view_logits(
                        outputs["policy_view_logits"],
                        visited,
                        available,
                    )
                    if args.policy_loss_type == "hard_ce":
                        loss_parts = two_head_policy_losses(
                            stop_logits,
                            view_logits,
                            targets,
                            is_stop,
                            is_environment_terminal,
                            view_loss_weight=args.view_loss_weight,
                        )
                    else:
                        loss_parts = dense_gain_policy_losses(
                            stop_logits,
                            view_logits,
                            candidate_gains,
                            candidate_valid_mask,
                            is_stop,
                            is_environment_terminal,
                            is_single_success,
                            include_ranking=args.policy_loss_type in ("gain_ranking", "gain_ranking_stop"),
                            gain_derived_stop=args.policy_loss_type == "gain_ranking_stop",
                            ranking_weight=args.ranking_weight,
                            temperature=args.gain_temperature,
                            stop_gain_threshold=args.stop_gain_threshold,
                            view_loss_weight=args.view_loss_weight,
                        )
                    loss = loss_parts["loss"]
                else:
                    logits = mask_visited_logits(outputs["policy_logits"], visited, available)
                    per_sample_loss = criterion(logits, targets)
                    learn_mask = policy_loss_mask(is_environment_terminal, args.stop_training_mode)
                    loss = (
                        per_sample_loss * learn_mask.to(dtype=per_sample_loss.dtype)
                    ).sum() / learn_mask.sum().clamp(min=1).to(dtype=per_sample_loss.dtype)

            final_group_size = len(loader) % args.gradient_accumulation_steps
            if final_group_size == 0:
                final_group_size = args.gradient_accumulation_steps
            accumulation_divisor = (
                final_group_size
                if batch_index >= len(loader) - final_group_size
                else args.gradient_accumulation_steps
            )
            scaler.scale(loss / accumulation_divisor).backward()
            should_step = (
                (batch_index + 1) % args.gradient_accumulation_steps == 0
                or (batch_index + 1) == len(loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            batch_size = targets.numel()
            environment_terminal_sum += int(is_environment_terminal.sum().item())
            if args.policy_arch == "two_head":
                stop_count = int(loss_parts["stop_learn_mask"].sum().item())
                view_count = int(loss_parts["view_learn_mask"].sum().item())
                stop_loss_sum += loss_parts["stop_loss"].detach().item() * stop_count
                stop_loss_count += stop_count
                view_loss_sum += loss_parts["view_loss"].detach().item() * view_count
                view_loss_count += view_count
                if args.policy_loss_type != "hard_ce":
                    valid_count = int(loss_parts["valid_candidate_count"].item())
                    ranking_count = int(loss_parts["ranking_row_mask"].sum().item())
                    dense_mask = loss_parts["view_learn_mask"]
                    dense_count = int(dense_mask.sum().item())
                    gain_loss_sum += float(loss_parts["gain_loss"].detach().item()) * valid_count
                    gain_abs_error_sum += float(loss_parts["gain_mae"].detach().item()) * valid_count
                    gain_loss_count += valid_count
                    ranking_loss_sum += float(loss_parts["ranking_loss"].detach().item()) * ranking_count
                    ranking_loss_count += ranking_count
                    if dense_count:
                        regret_sum += float(loss_parts["candidate_regret"][dense_mask].detach().sum().item())
                        positive_selected_sum += int((loss_parts["selected_gain"][dense_mask] > 0).sum().item())
                        ranking_correct_sum += int(loss_parts["ranking_correct"][dense_mask].sum().item())
                        dense_row_sum += dense_count

                actions, stop_predictions, view_predictions = two_head_action_predictions(
                    stop_logits,
                    view_logits,
                    visited,
                    available,
                    dataset.stop_action_id,
                    stop_threshold=args.stop_threshold,
                )
                policy_mask = loss_parts["stop_learn_mask"]
                metric_stop_targets = loss_parts.get("stop_targets", is_stop).to(dtype=torch.bool)
                true_stop = metric_stop_targets & policy_mask
                true_continue = ~metric_stop_targets & policy_mask
                stop_tp_sum += int((stop_predictions & true_stop).sum().item())
                stop_fn_sum += int((~stop_predictions & true_stop).sum().item())
                stop_fp_sum += int((stop_predictions & true_continue).sum().item())
                stop_tn_sum += int((~stop_predictions & true_continue).sum().item())
                correct_sum += int(actions[policy_mask].eq(targets[policy_mask]).sum().item())
                total_sum += int(policy_mask.sum().item())

                view_mask = ~is_stop
                view_total_sum += int(view_mask.sum().item())
                if view_mask.any():
                    view_correct_sum += int(view_predictions[view_mask].eq(targets[view_mask]).sum().item())
                    topk = view_logits[view_mask].topk(min(3, view_logits.shape[1]), dim=1).indices
                    view_top3_correct_sum += int(topk.eq(targets[view_mask, None]).any(dim=1).sum().item())
                if args.policy_loss_type != "hard_ce":
                    dense_mask = loss_parts["view_learn_mask"]
                    best_gain = loss_parts["best_gain"]
                    false_stop_gain_sum += int(
                        (stop_predictions & dense_mask & (best_gain > args.stop_gain_threshold)).sum().item()
                    )
                    redundant_continue_sum += int(
                        (~stop_predictions & dense_mask & (best_gain <= args.stop_gain_threshold)).sum().item()
                    )
            else:
                preds = logits.argmax(dim=1)
                loss_sum += loss.detach().item() * batch_size
                loss_count += int(learn_mask.sum().item())
                correct = preds.eq(targets)
                correct_sum += int(correct[learn_mask].sum().item())
                total_sum += int(learn_mask.sum().item())
                policy_stop_mask = is_stop & ~is_environment_terminal
                view_mask = ~is_stop
                policy_stop_total_sum += int(policy_stop_mask.sum().item())
                view_total_sum += int(view_mask.sum().item())
                if args.stop_training_mode == "policy_only":
                    skipped_environment_terminal_sum += int(is_environment_terminal.sum().item())
                if policy_stop_mask.any():
                    policy_stop_correct_sum += int(correct[policy_stop_mask].sum().item())
                if view_mask.any():
                    view_correct_sum += int(correct[view_mask].sum().item())

        loss_sum = reduce_sum(loss_sum, device, args.distributed)
        loss_count = reduce_sum(loss_count, device, args.distributed)
        stop_loss_sum = reduce_sum(stop_loss_sum, device, args.distributed)
        stop_loss_count = reduce_sum(stop_loss_count, device, args.distributed)
        view_loss_sum = reduce_sum(view_loss_sum, device, args.distributed)
        view_loss_count = reduce_sum(view_loss_count, device, args.distributed)
        gain_loss_sum = reduce_sum(gain_loss_sum, device, args.distributed)
        gain_loss_count = reduce_sum(gain_loss_count, device, args.distributed)
        ranking_loss_sum = reduce_sum(ranking_loss_sum, device, args.distributed)
        ranking_loss_count = reduce_sum(ranking_loss_count, device, args.distributed)
        gain_abs_error_sum = reduce_sum(gain_abs_error_sum, device, args.distributed)
        regret_sum = reduce_sum(regret_sum, device, args.distributed)
        dense_row_sum = reduce_sum(dense_row_sum, device, args.distributed)
        positive_selected_sum = reduce_sum(positive_selected_sum, device, args.distributed)
        ranking_correct_sum = reduce_sum(ranking_correct_sum, device, args.distributed)
        false_stop_gain_sum = reduce_sum(false_stop_gain_sum, device, args.distributed)
        redundant_continue_sum = reduce_sum(redundant_continue_sum, device, args.distributed)
        correct_sum = reduce_sum(correct_sum, device, args.distributed)
        total_sum = reduce_sum(total_sum, device, args.distributed)
        policy_stop_correct_sum = reduce_sum(policy_stop_correct_sum, device, args.distributed)
        policy_stop_total_sum = reduce_sum(policy_stop_total_sum, device, args.distributed)
        view_correct_sum = reduce_sum(view_correct_sum, device, args.distributed)
        view_top3_correct_sum = reduce_sum(view_top3_correct_sum, device, args.distributed)
        view_total_sum = reduce_sum(view_total_sum, device, args.distributed)
        stop_tp_sum = reduce_sum(stop_tp_sum, device, args.distributed)
        stop_tn_sum = reduce_sum(stop_tn_sum, device, args.distributed)
        stop_fp_sum = reduce_sum(stop_fp_sum, device, args.distributed)
        stop_fn_sum = reduce_sum(stop_fn_sum, device, args.distributed)
        environment_terminal_sum = reduce_sum(environment_terminal_sum, device, args.distributed)
        skipped_environment_terminal_sum = reduce_sum(skipped_environment_terminal_sum, device, args.distributed)

        acc = correct_sum / max(total_sum, 1)
        view_acc = view_correct_sum / max(view_total_sum, 1)
        if args.policy_arch == "two_head":
            avg_stop_loss = stop_loss_sum / max(stop_loss_count, 1)
            avg_view_loss = view_loss_sum / max(view_loss_count, 1)
            avg_loss = avg_stop_loss + args.view_loss_weight * avg_view_loss
            stop_recall = stop_tp_sum / max(stop_tp_sum + stop_fn_sum, 1)
            continue_recall = stop_tn_sum / max(stop_tn_sum + stop_fp_sum, 1)
            stop_balanced_acc = (stop_recall + continue_recall) / 2.0
            stop_f1 = 2.0 * stop_tp_sum / max(2.0 * stop_tp_sum + stop_fp_sum + stop_fn_sum, 1)
            pred_stop_rate = (stop_tp_sum + stop_fp_sum) / max(total_sum, 1)
            false_stop_rate = stop_fp_sum / max(stop_fp_sum + stop_tn_sum, 1)
            view_top3 = view_top3_correct_sum / max(view_total_sum, 1)
            selection_score = (stop_balanced_acc + view_acc) / 2.0
            avg_gain_loss = gain_loss_sum / max(gain_loss_count, 1)
            avg_ranking_loss = ranking_loss_sum / max(ranking_loss_count, 1)
            gain_mae = gain_abs_error_sum / max(gain_loss_count, 1)
            candidate_regret = regret_sum / max(dense_row_sum, 1)
            positive_gain_precision = positive_selected_sum / max(dense_row_sum, 1)
            ranking_top1 = ranking_correct_sum / max(dense_row_sum, 1)
            false_stop_gain_rate = false_stop_gain_sum / max(dense_row_sum, 1)
            redundant_continue_rate = redundant_continue_sum / max(dense_row_sum, 1)
        else:
            avg_loss = loss_sum / max(loss_count, 1)
            policy_stop_acc = policy_stop_correct_sum / max(policy_stop_total_sum, 1)
            selection_score = acc

        val_metrics = None
        if val_loader is not None:
            val_metrics = evaluate_policy_states(model_train, val_loader, val_dataset, args, device)

        if rank == 0:
            head_lr = optimizer.param_groups[0]["lr"]
            trunk_lr = next(
                (
                    group["lr"]
                    for group in optimizer.param_groups
                    if group.get("group_name") == "policy_trunk"
                ),
                0.0,
            )
            if args.policy_arch == "two_head":
                print(
                    f"[PolicyTrain] epoch={epoch + 1}/{args.epochs} loss={avg_loss:.6f} "
                    f"action_acc={acc:.6f} stop_balanced_acc={stop_balanced_acc:.6f} "
                    f"stop_f1={stop_f1:.6f} pred_stop_rate={pred_stop_rate:.6f} "
                    f"false_stop_rate={false_stop_rate:.6f} view_top1={view_acc:.6f} "
                    f"view_top3={view_top3:.6f} gain_mae={gain_mae:.6f} "
                    f"candidate_regret={candidate_regret:.6f} ranking_top1={ranking_top1:.6f} "
                    f"env_terminal={environment_terminal_sum:.0f}",
                    flush=True,
                )
                with open(os.path.join(args.output_dir, "policy_train_metrics.txt"), "a") as handle:
                    handle.write(
                        f"{epoch + 1}\t{avg_loss:.8f}\t{avg_stop_loss:.8f}\t{avg_view_loss:.8f}\t"
                        f"{acc:.8f}\t{stop_balanced_acc:.8f}\t{stop_f1:.8f}\t{pred_stop_rate:.8f}\t"
                        f"{false_stop_rate:.8f}\t{view_acc:.8f}\t{view_top3:.8f}\t{selection_score:.8f}\t"
                        f"{avg_gain_loss:.8f}\t{avg_ranking_loss:.8f}\t{gain_mae:.8f}\t"
                        f"{candidate_regret:.8f}\t{positive_gain_precision:.8f}\t{ranking_top1:.8f}\t"
                        f"{false_stop_gain_rate:.8f}\t{redundant_continue_rate:.8f}\t{dense_row_sum:.0f}\t"
                        f"{environment_terminal_sum:.0f}\t{head_lr:.8g}\t{trunk_lr:.8g}\n"
                    )
                metrics = {
                    "loss": avg_loss,
                    "stop_loss": avg_stop_loss,
                    "view_loss": avg_view_loss,
                    "action_acc": acc,
                    "stop_balanced_acc": stop_balanced_acc,
                    "stop_f1": stop_f1,
                    "pred_stop_rate": pred_stop_rate,
                    "false_stop_rate": false_stop_rate,
                    "view_top1": view_acc,
                    "view_top3": view_top3,
                    "selection_score": selection_score,
                    "gain_loss": avg_gain_loss,
                    "ranking_loss": avg_ranking_loss,
                    "gain_mae": gain_mae,
                    "candidate_regret": candidate_regret,
                    "positive_gain_precision": positive_gain_precision,
                    "ranking_top1": ranking_top1,
                    "false_stop_gain_rate": false_stop_gain_rate,
                    "redundant_continue_rate": redundant_continue_rate,
                    "dense_rows": dense_row_sum,
                    "environment_terminal_samples": environment_terminal_sum,
                    "head_lr": head_lr,
                    "trunk_lr": trunk_lr,
                }
            else:
                print(
                    f"[PolicyTrain] epoch={epoch + 1}/{args.epochs} "
                    f"loss={avg_loss:.6f} acc={acc:.6f} policy_stop_acc={policy_stop_acc:.6f} "
                    f"view_acc={view_acc:.6f} env_terminal={environment_terminal_sum:.0f} "
                    f"skipped_env_terminal={skipped_environment_terminal_sum:.0f}",
                    flush=True,
                )
                with open(os.path.join(args.output_dir, "policy_train_metrics.txt"), "a") as handle:
                    handle.write(
                        f"{epoch + 1}\t{avg_loss:.8f}\t{acc:.8f}\t{policy_stop_acc:.8f}\t{view_acc:.8f}\t"
                        f"{environment_terminal_sum:.0f}\t{skipped_environment_terminal_sum:.0f}\t"
                        f"{head_lr:.8g}\t{trunk_lr:.8g}\n"
                    )
                metrics = {
                    "loss": avg_loss,
                    "acc": acc,
                    "policy_stop_acc": policy_stop_acc,
                    "view_acc": view_acc,
                    "environment_terminal_samples": environment_terminal_sum,
                    "skipped_environment_terminal_samples": skipped_environment_terminal_sum,
                    "head_lr": head_lr,
                    "trunk_lr": trunk_lr,
                }
            if val_metrics is not None:
                with open(os.path.join(args.output_dir, "policy_val_state_metrics.txt"), "a") as handle:
                    handle.write(
                        f"{epoch + 1}\t{val_metrics['loss']:.8f}\t{val_metrics['action_acc']:.8f}\t"
                        f"{val_metrics['view_top1']:.8f}\t{val_metrics['pred_stop_rate']:.8f}\t"
                        f"{val_metrics['gain_mae']:.8f}\t{val_metrics['candidate_regret']:.8f}\t"
                        f"{val_metrics['positive_gain_precision']:.8f}\t{val_metrics['ranking_top1']:.8f}\t"
                        f"{val_metrics['false_stop_gain_rate']:.8f}\t{val_metrics['redundant_continue_rate']:.8f}\t"
                        f"{val_metrics['dense_rows']:.0f}\t"
                        f"{val_metrics['samples']:.0f}\n"
                    )
                print(
                    f"[PolicyValState] epoch={epoch + 1}/{args.epochs} loss={val_metrics['loss']:.6f} "
                    f"action_acc={val_metrics['action_acc']:.6f} view_top1={val_metrics['view_top1']:.6f} "
                    f"pred_stop_rate={val_metrics['pred_stop_rate']:.6f} "
                    f"candidate_regret={val_metrics['candidate_regret']:.6f} "
                    f"ranking_top1={val_metrics['ranking_top1']:.6f} "
                    f"(logging only; not checkpoint selection)",
                    flush=True,
                )
            if args.save_best and selection_score >= best_score:
                best_score = selection_score
                torch.save(
                    policy_checkpoint(model, args, epoch + 1, metrics, optimizer, scaler, best_score),
                    os.path.join(args.output_dir, "best_policy_head.pth"),
                )
            epoch_checkpoint = os.path.join(
                args.output_dir, f"ep{epoch + 1:03d}_policy_head.pth"
            )
            if args.epoch_end_script or (
                args.save_period > 0 and (epoch + 1) % args.save_period == 0
            ):
                torch.save(
                    policy_checkpoint(model, args, epoch + 1, metrics, optimizer, scaler, best_score),
                    epoch_checkpoint,
                )
            if args.save_last:
                torch.save(
                    policy_checkpoint(model, args, epoch + 1, metrics, optimizer, scaler, best_score),
                    os.path.join(args.output_dir, "last_policy_head.pth"),
                )
            run_epoch_end_script(
                args.epoch_end_script,
                epoch_checkpoint,
                epoch + 1,
                args.output_dir,
                stage="sft",
            )

        if args.distributed:
            dist.barrier()

    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
