#!/usr/bin/env python3
"""Train the ActiveMoPT two-head view policy with online GRPO rollouts."""

import argparse
import contextlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.func import functional_call
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from LAM.LAM import LAM
from RL_Traing.dataloader import (
    CandidateGainIndex,
    ImageFeatureCache,
    ImageLRUCache,
    OnlineEpisodeDataset,
)
from RL_Traing.grpo import (
    clipped_grpo_loss,
    depthwise_return_to_go_advantages,
)
from RL_Traing.policy_distribution import (
    joint_action_log_probs,
    sample_joint_actions,
    selected_action_log_probs,
)
from RL_Traing.rewards import RewardConfig, trajectory_reward
from experiments.policy_closed_loop_rollout import box_iou_cxcywh
from utils.policy_training import (
    POLICY_STATE_ABLATIONS,
    POLICY_PATH_TRUNK_PREFIXES,
    freeze_policy_heads,
    policy_head_prefixes,
    policy_optimizer_param_groups,
    two_head_action_predictions,
)
from utils.checkpoint_paths import checkpoint_reference, resolve_base_weights
from utils.checkpoint_selection import METRIC_FIELDS, selection_score, resume_selection_score
from utils.training_mv_helpers import load_matching_weights
from utils.utils import seed_everything


@dataclass
class ActionRecord:
    state_view_ids: tuple
    action: int
    old_log_prob: float
    reference_log_prob: float
    advantage: float = 0.0


@dataclass
class SampledTrajectory:
    state_view_ids: list
    ious: list = field(default_factory=list)
    center_distances: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    best_view_flags: list = field(default_factory=list)
    best_view_eligible: int = 0
    termination: str = ""
    reward: dict = field(default_factory=dict)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("1", "true", "yes", "y"):
        return True
    if value in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("expected a boolean")


def parse_args():
    parser = argparse.ArgumentParser(description="Online GRPO for ActiveMoPT view selection")
    parser.add_argument("--policy_checkpoint", required=True, type=str)
    parser.add_argument("--base_weights", default="", type=str,
                        help="Override the adapted localizer associated with this policy")
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--data_root", default="/path/to/", type=str)
    parser.add_argument("--train_file", default="train_MoP.npy", type=str)
    parser.add_argument(
        "--train_scene_ids_file",
        default=str(PROJECT_ROOT / "outputs/oracle/scene_splits.json"),
    )
    parser.add_argument("--train_scene_ids_key", default="train_scene_ids")
    parser.add_argument("--eval_file", default="test_MoP.npy", type=str)
    parser.add_argument("--selection_metric", choices=tuple(METRIC_FIELDS), default="miou",
                        help="Closed-loop metric maximized when saving the best GRPO policy")
    parser.add_argument("--eval_scene_ids_file", default="", type=str)
    parser.add_argument("--eval_scene_ids_key", default="", type=str)
    parser.add_argument(
        "--candidate_manifest",
        default=str(PROJECT_ROOT / "outputs/oracle/manifest.pkl"),
    )
    parser.add_argument("--dinov2_path", default=str(PROJECT_ROOT / "assets/models/dinov2-base"))
    parser.add_argument("--clip_path", default=str(PROJECT_ROOT / "assets/clip/ViT-L-14.pt"))
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "outputs/grpo"))
    parser.add_argument("--q_imgsz", default=512, type=int)
    parser.add_argument("--re_imgsz", default=512, type=int)
    parser.add_argument(
        "--prompt_mode",
        default="all",
        choices=["point", "click", "box", "text", "all", "random"],
        help="input modalities for RL rollouts; random assigns one stable non-empty subset per target",
    )
    parser.add_argument(
        "--eval_prompt_mode",
        default="",
        choices=["", "point", "click", "box", "text", "all", "random"],
        help="evaluation prompt protocol; empty reuses --prompt_mode",
    )
    parser.add_argument("--max_views", default=7, type=int)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--max_train_episodes", default=None, type=int)
    parser.add_argument("--num_generations", default=4, type=int)
    parser.add_argument(
        "--episodes_per_optimizer_step",
        default=None,
        type=int,
        help=(
            "rollout-episode budget represented by one optimizer step; defaults "
            "to num_generations"
        ),
    )
    parser.add_argument(
        "--outer_batch_size",
        default=1,
        type=int,
        help="number of independent prompts whose rollout forwards are batched together",
    )
    parser.add_argument(
        "--image_cache_max_items",
        default=0,
        type=int,
        help="decoded-image LRU entries per rank; 0 keeps the legacy per-call cache",
    )
    parser.add_argument(
        "--cache_image_features",
        default=True,
        type=str2bool,
        nargs="?",
        const=True,
        help="cache frozen DINO outputs within each prompt/scene",
    )
    parser.add_argument(
        "--image_feature_cache_mib",
        default=0,
        type=float,
        help="persistent frozen-feature cache budget per rank; 0 uses outer-batch scope",
    )
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--learning_rate", default=1e-5, type=float)
    parser.add_argument("--trunk_learning_rate", default=1e-7, type=float)
    parser.add_argument(
        "--train_scope",
        default="heads_only",
        choices=["heads_only", "joint_rl"],
        help="joint_rl also updates the non-encoder localization transformer path",
    )
    parser.add_argument(
        "--policy_state_ablation",
        default="full",
        choices=POLICY_STATE_ABLATIONS,
        help="policy-visible state intervention; localization predictions stay unchanged",
    )
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--grpo_iterations", default=1, type=int)
    parser.add_argument("--replay_batch_size", default=4, type=int)
    parser.add_argument("--clip_epsilon", default=0.2, type=float)
    parser.add_argument("--kl_beta", default=0.02, type=float)
    parser.add_argument("--entropy_coefficient", default=0.0, type=float)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--fp16", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--first_iou_weight", default=0.0, type=float)
    parser.add_argument("--gain_weight", default=1.0, type=float)
    parser.add_argument("--final_iou_weight", default=0.0, type=float)
    parser.add_argument("--view_cost", default=0.01, type=float)
    parser.add_argument("--center_weight", default=3.0, type=float)
    parser.add_argument("--center_delta_clip", default=0.05, type=float)
    parser.add_argument("--best_view_bonus", default=0.0, type=float)
    parser.add_argument("--peak_regret_weight", default=0.0, type=float)
    parser.add_argument("--best_view_tolerance", default=0.0, type=float)
    parser.add_argument("--candidate_iou_tolerance", default=0.02, type=float)
    parser.add_argument("--eval_every_steps", default=500, type=int)
    parser.add_argument("--eval_max_episodes", default=None, type=int)
    parser.add_argument("--eval_stop_threshold", default=0.5, type=float)
    parser.add_argument("--save_every_steps", default=100, type=int)
    parser.add_argument("--log_every_steps", default=1, type=int)
    parser.add_argument("--cuda_memory_fraction", default=0.9, type=float)
    parser.add_argument(
        "--epoch_end_script",
        default="",
        help="optional shell script run after each durable GRPO epoch checkpoint",
    )
    return parser.parse_args()


def validate_args(args):
    if args.num_generations < 2:
        raise ValueError("--num_generations must be >= 2 for group-relative advantages")
    if args.episodes_per_optimizer_step is None:
        args.episodes_per_optimizer_step = args.num_generations
    if args.episodes_per_optimizer_step < 1:
        raise ValueError("--episodes_per_optimizer_step must be >= 1")
    if args.outer_batch_size < 1:
        raise ValueError("--outer_batch_size must be >= 1")
    if args.image_cache_max_items < 0:
        raise ValueError("--image_cache_max_items must be >= 0")
    if args.image_feature_cache_mib < 0:
        raise ValueError("--image_feature_cache_mib must be >= 0")
    if args.max_views < 1:
        raise ValueError("--max_views must be >= 1")
    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.epochs < 1 or args.grpo_iterations < 1:
        raise ValueError("epochs and grpo_iterations must be >= 1")
    if args.replay_batch_size < 1:
        raise ValueError("--replay_batch_size must be >= 1")
    if args.eval_every_steps < 0 or args.save_every_steps < 0:
        raise ValueError("step intervals cannot be negative")
    if args.learning_rate <= 0 or args.trunk_learning_rate <= 0:
        raise ValueError("policy and trunk learning rates must be positive")
    if args.best_view_bonus != 0.0 and not args.candidate_manifest:
        raise ValueError("non-zero --best_view_bonus requires --candidate_manifest")
    if args.first_iou_weight != 0.0 or args.final_iou_weight != 0.0:
        raise ValueError("first/final IoU weights must be zero for return-to-go GRPO")
    if args.center_delta_clip <= 0:
        raise ValueError("--center_delta_clip must be positive")
    if args.peak_regret_weight < 0:
        raise ValueError("--peak_regret_weight must be non-negative")
    if args.policy_state_ablation != "full" and args.train_scope != "heads_only":
        raise ValueError(
            "policy state ablations require --train_scope heads_only so the "
            "localizer stays fixed"
        )


def distributed_context():
    """Initialize torchrun workers; single-process launches remain unchanged."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        if not torch.cuda.is_available():
            raise RuntimeError("multi-process GRPO requires CUDA/NCCL")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def generation_count_for_rank(total, world_size, rank):
    """Split one GRPO prompt group across rollout workers without dropping samples."""
    if total < world_size:
        raise ValueError("--num_generations must be >= the distributed world size")
    base, remainder = divmod(total, world_size)
    return base + int(rank < remainder)


def resume_epoch_position(resume_payload, episodes_per_epoch):
    """Return zero-based epoch and within-epoch offset, including legacy checkpoints."""
    epoch_number = max(int(resume_payload.get("epoch", 1)), 1)
    global_step = max(int(resume_payload.get("global_step", 0)), 0)
    epoch_step = resume_payload.get("epoch_step")
    if epoch_step is None:
        epoch_step = global_step - (epoch_number - 1) * episodes_per_epoch
    epoch_step = min(max(int(epoch_step), 0), episodes_per_epoch)
    if epoch_step >= episodes_per_epoch:
        return epoch_number, 0
    return epoch_number - 1, epoch_step


def autocast_context(device, enabled):
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def model_forward(model, batch):
    kwargs = {
        "policy_visited": batch["visited"],
        "policy_state_lengths": batch["state_lengths"],
        "policy_last_view_ids": batch["last_view_ids"],
    }
    if "policy_image_features" in batch:
        kwargs["policy_image_features"] = batch["policy_image_features"]
    return model(
        batch["q_imgs"],
        batch["re_imgs"],
        batch["q_xys"],
        batch["q_boxes"],
        batch["texts"],
        **kwargs,
    )


def reference_forward(model, reference_parameters, batch):
    args = (
        batch["q_imgs"],
        batch["re_imgs"],
        batch["q_xys"],
        batch["q_boxes"],
        batch["texts"],
    )
    kwargs = {
        "policy_visited": batch["visited"],
        "policy_state_lengths": batch["state_lengths"],
        "policy_last_view_ids": batch["last_view_ids"],
    }
    if "policy_image_features" in batch:
        kwargs["policy_image_features"] = batch["policy_image_features"]
    return functional_call(model, reference_parameters, args=args, kwargs=kwargs, strict=False)


def attach_policy_image_features(model, batch, feature_cache):
    """Attach one shared frozen-backbone encoding to a policy batch."""
    if feature_cache is None:
        batch.pop("policy_image_features", None)
        return
    batch["policy_image_features"] = model.encode_policy_images(
        batch["q_imgs"],
        batch["re_imgs"],
        q_image_keys=batch.get("q_image_keys"),
        re_image_keys=batch.get("re_image_keys"),
        feature_cache=feature_cache,
    )


def normalized_center_distances(predictions, targets):
    return torch.linalg.vector_norm(predictions[:, :2] - targets[:, :2], dim=-1) / math.sqrt(2.0)


def collect_trajectory_groups(
    model,
    reference_parameters,
    dataset,
    episode_indices,
    candidate_index,
    reward_config,
    args,
    device,
    num_generations=None,
    image_cache=None,
    feature_cache=None,
):
    if not episode_indices:
        raise ValueError("episode_indices cannot be empty")
    specs = [dataset[int(episode_index)] for episode_index in episode_indices]
    generation_count = args.num_generations if num_generations is None else int(num_generations)
    trajectories_by_prompt = [
        [
            SampledTrajectory(state_view_ids=[spec.start_view_id])
            for _ in range(generation_count)
        ]
        for spec in specs
    ]
    active_by_prompt = [list(range(generation_count)) for _ in specs]
    image_cache = {} if image_cache is None else image_cache
    model.eval()

    while any(active_by_prompt):
        spec_sequence_pairs = []
        row_references = []
        for prompt_index, active in enumerate(active_by_prompt):
            trajectories = trajectories_by_prompt[prompt_index]
            for trajectory_index in active:
                spec_sequence_pairs.append(
                    (specs[prompt_index], trajectories[trajectory_index].state_view_ids)
                )
                row_references.append((prompt_index, trajectory_index))
        batch = dataset.model_batch_multi(
            spec_sequence_pairs,
            device,
            image_cache=image_cache,
        )
        with torch.no_grad(), autocast_context(device, args.fp16):
            attach_policy_image_features(model, batch, feature_cache)
            outputs = model_forward(model, batch)
            reference_outputs = reference_forward(model, reference_parameters, batch)
            policy_log_probs = joint_action_log_probs(
                outputs["policy_stop_logits"],
                outputs["policy_view_logits"],
                batch["visited"],
                batch["available"],
                args.temperature,
            )
            reference_log_probs = joint_action_log_probs(
                reference_outputs["policy_stop_logits"],
                reference_outputs["policy_view_logits"],
                batch["visited"],
                batch["available"],
                args.temperature,
            )
            ious = box_iou_cxcywh(outputs["policy_pred_boxes"], batch["gt_boxes"])
            distances = normalized_center_distances(outputs["policy_pred_boxes"], batch["gt_boxes"])

        decision_rows = []
        next_active_by_prompt = [[] for _ in specs]
        for row, (prompt_index, trajectory_index) in enumerate(row_references):
            trajectory = trajectories_by_prompt[prompt_index][trajectory_index]
            trajectory.ious.append(float(ious[row].item()))
            trajectory.center_distances.append(float(distances[row].item()))
            valid_views = (
                (batch["available"][row] > 0)
                & (batch["visited"][row] <= 0)
            )
            if len(trajectory.state_view_ids) >= args.max_views:
                trajectory.termination = "max_views"
            elif not bool(valid_views.any().item()):
                trajectory.termination = "no_candidates"
            else:
                decision_rows.append(row)

        if decision_rows:
            rows = torch.tensor(decision_rows, device=device, dtype=torch.long)
            sampled_actions, sampled_log_probs, _ = sample_joint_actions(policy_log_probs[rows])
            sampled_reference = selected_action_log_probs(reference_log_probs[rows], sampled_actions)
            for local_row, row in enumerate(decision_rows):
                prompt_index, trajectory_index = row_references[row]
                spec = specs[prompt_index]
                trajectory = trajectories_by_prompt[prompt_index][trajectory_index]
                action = int(sampled_actions[local_row].item())
                trajectory.actions.append(
                    ActionRecord(
                        state_view_ids=tuple(trajectory.state_view_ids),
                        action=action,
                        old_log_prob=float(sampled_log_probs[local_row].item()),
                        reference_log_prob=float(sampled_reference[local_row].item()),
                    )
                )
                if action == 54:
                    trajectory.termination = "policy_stop"
                    continue
                best = None
                if candidate_index is not None:
                    best = candidate_index.is_best_view(
                        spec,
                        trajectory.state_view_ids,
                        action,
                        dataset.available_mask(spec),
                        tolerance=args.best_view_tolerance,
                        current_iou=trajectory.ious[-1],
                        iou_tolerance=args.candidate_iou_tolerance,
                    )
                    if best is not None:
                        trajectory.best_view_eligible += 1
                trajectory.best_view_flags.append(None if best is None else bool(best))
                trajectory.state_view_ids.append(action)
                next_active_by_prompt[prompt_index].append(trajectory_index)
        active_by_prompt = next_active_by_prompt

    groups = []
    for spec, trajectories in zip(specs, trajectories_by_prompt):
        for trajectory in trajectories:
            breakdown = trajectory_reward(
                trajectory.ious,
                trajectory.center_distances,
                trajectory.best_view_flags,
                trajectory.best_view_eligible,
                reward_config,
            )
            trajectory.reward = breakdown.to_dict()
        trajectory_rewards = torch.tensor(
            [trajectory.reward["total"] for trajectory in trajectories],
            dtype=torch.float32,
        )
        # Keep the scalar reward vector in the public rollout return for
        # diagnostics/backward compatibility.  It is never assigned to actions;
        # training computes depth-wise return-to-go advantages below.
        groups.append((spec, trajectories, trajectory_rewards))
    return groups


def trajectory_action_returns(trajectory):
    """Align transition return-to-go values with sampled actions.

    A policy STOP action terminates without adding a view, so it receives zero
    return.  Max-view/no-candidate termination has no explicit terminal action.
    """
    returns = [float(value) for value in trajectory.reward.get("returns_to_go", ())]
    if len(trajectory.actions) == len(returns) + 1:
        returns.append(0.0)
    elif len(trajectory.actions) != len(returns):
        raise ValueError(
            "trajectory action count must equal transitions or transitions plus STOP"
        )
    return returns


def collect_trajectory_group(
    model,
    reference_parameters,
    dataset,
    episode_index,
    candidate_index,
    reward_config,
    args,
    device,
    num_generations=None,
    image_cache=None,
    feature_cache=None,
):
    """Backward-compatible single-prompt wrapper around outer-batch rollout."""
    return collect_trajectory_groups(
        model,
        reference_parameters,
        dataset,
        [episode_index],
        candidate_index,
        reward_config,
        args,
        device,
        num_generations=num_generations,
        image_cache=image_cache,
        feature_cache=feature_cache,
    )[0]


def update_policy(
    model,
    optimizer,
    scaler,
    dataset,
    spec,
    records,
    args,
    device,
    global_record_count=None,
    distributed_world_size=1,
    skip_zero_advantage=False,
    image_cache=None,
    feature_cache=None,
):
    if skip_zero_advantage:
        return {
            "loss": 0.0,
            "policy_loss": 0.0,
            "kl": 0.0,
            "entropy": 0.0,
            "clip_fraction": 0.0,
            "ratio_mean": 1.0,
            "grad_norm": 0.0,
            "skipped_zero_advantage": True,
        }
    if not records:
        raise ValueError("every rollout rank must contribute at least one action record")
    global_record_count = global_record_count or len(records)
    image_cache = {} if image_cache is None else image_cache
    aggregate = {key: 0.0 for key in ("loss", "policy_loss", "kl", "entropy", "clip_fraction", "ratio_mean")}
    aggregate_weight = 0
    final_grad_norm = 0.0
    skipped_nonfinite = False
    model.eval()  # Disable policy-adapter dropout; sampling randomness comes from temperature.
    for _ in range(args.grpo_iterations):
        order = list(range(len(records)))
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(order), args.replay_batch_size):
            indices = order[start : start + args.replay_batch_size]
            batch_records = [records[index] for index in indices]
            batch = dataset.model_batch(
                spec,
                [record.state_view_ids for record in batch_records],
                device,
                image_cache=image_cache,
            )
            actions = torch.tensor([record.action for record in batch_records], device=device)
            old = torch.tensor([record.old_log_prob for record in batch_records], device=device)
            reference = torch.tensor([record.reference_log_prob for record in batch_records], device=device)
            advantages = torch.tensor([record.advantage for record in batch_records], device=device)
            with autocast_context(device, args.fp16):
                attach_policy_image_features(model, batch, feature_cache)
                outputs = model_forward(model, batch)
                log_probs = joint_action_log_probs(
                    outputs["policy_stop_logits"],
                    outputs["policy_view_logits"],
                    batch["visited"],
                    batch["available"],
                    args.temperature,
                )
                current = selected_action_log_probs(log_probs, actions)
                probabilities = log_probs.exp()
                entropy = -(probabilities * log_probs.nan_to_num(neginf=0.0)).sum(dim=-1)
                terms = clipped_grpo_loss(
                    current,
                    old,
                    reference,
                    advantages,
                    clip_epsilon=args.clip_epsilon,
                    kl_beta=args.kl_beta,
                    entropy=entropy,
                    entropy_coefficient=args.entropy_coefficient,
                )
                # Every rank contributes its fraction of the global action batch.
                # Gradients are summed below, producing the exact global mean.
                chunk_weight = len(batch_records) / global_record_count
                scaled_loss = terms["loss"] * chunk_weight
            scaler.scale(scaled_loss).backward()
            for key in aggregate:
                aggregate[key] += float(terms[key].detach().item()) * len(batch_records)
            aggregate_weight += len(batch_records)
        scaler.unscale_(optimizer)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if distributed_world_size > 1:
            for parameter in trainable_parameters:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
            finite = torch.tensor(
                int(
                    all(
                        bool(torch.isfinite(parameter.grad).all().item())
                        for parameter in trainable_parameters
                    )
                ),
                device=device,
                dtype=torch.int32,
            )
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite.item()):
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.update(new_scale=max(float(scaler.get_scale()) / 2.0, 1.0))
                skipped_nonfinite = True
                continue
            gradients = [parameter.grad for parameter in trainable_parameters]
            flat_gradients = torch._utils._flatten_dense_tensors(gradients)
            dist.all_reduce(flat_gradients, op=dist.ReduceOp.SUM)
            for gradient, synchronized in zip(
                gradients,
                torch._utils._unflatten_dense_tensors(flat_gradients, gradients),
            ):
                gradient.copy_(synchronized)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            args.max_grad_norm,
        )
        final_grad_norm = float(grad_norm.item())
        scaler.step(optimizer)
        scaler.update()
    if distributed_world_size > 1:
        metric_keys = tuple(aggregate)
        packed = torch.tensor(
            [aggregate[key] for key in metric_keys] + [float(aggregate_weight)],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        aggregate_weight = int(packed[-1].item())
        aggregate = {
            key: float(packed[index].item())
            for index, key in enumerate(metric_keys)
        }
    for key in aggregate:
        aggregate[key] /= max(aggregate_weight, 1)
    aggregate["grad_norm"] = final_grad_norm
    aggregate["skipped_zero_advantage"] = False
    aggregate["skipped_nonfinite"] = skipped_nonfinite
    return aggregate


@torch.no_grad()
def evaluate_policy(model, dataset, args, device, output_dir, rank=0, world_size=1):
    """Deterministic closed-loop selection evaluation on the configured set."""
    model.eval()
    output_dir = Path(output_dir)
    local_output_dir = output_dir if world_size == 1 else output_dir / f"shard_{rank}"
    local_output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = local_output_dir / "episodes.jsonl"
    final_ious = []
    initial_ious = []
    best_ious = []
    peak_to_final_gaps = []
    views_used = []
    stop_count = 0
    started = time.time()
    image_cache = (
        ImageLRUCache(args.image_cache_max_items)
        if args.image_cache_max_items > 0
        else {}
    )
    feature_cache = (
        ImageFeatureCache(args.image_feature_cache_mib)
        if args.cache_image_features
        else None
    )
    with episodes_path.open("w", encoding="utf-8") as handle:
        episode_indices = range(rank, len(dataset), world_size)
        for episode_index in tqdm(
            episode_indices,
            desc=f"GRPO eval rank {rank}",
            leave=False,
            disable=rank != 0,
        ):
            spec = dataset[episode_index]
            states = [spec.start_view_id]
            steps = []
            termination = ""
            while True:
                batch = dataset.model_batch(spec, [states], device, image_cache=image_cache)
                with autocast_context(device, args.fp16):
                    attach_policy_image_features(model, batch, feature_cache)
                    outputs = model_forward(model, batch)
                iou = float(box_iou_cxcywh(outputs["policy_pred_boxes"], batch["gt_boxes"])[0].item())
                actions, stop_predictions, _ = two_head_action_predictions(
                    outputs["policy_stop_logits"],
                    outputs["policy_view_logits"],
                    batch["visited"],
                    batch["available"],
                    stop_action_id=54,
                    stop_threshold=args.eval_stop_threshold,
                )
                action = int(actions.item())
                if len(states) >= args.max_views:
                    termination = "max_views"
                elif bool(stop_predictions.item()):
                    termination = "policy_stop"
                steps.append({"state_view_ids": list(states), "iou": iou, "action": "STOP" if termination else action})
                if termination:
                    break
                states.append(action)
            episode = {
                "target_id": spec.target_id,
                "scene_id": spec.scene_id,
                "drone": spec.drone_path,
                "annotation_index": spec.annotation_index,
                "final_iou": iou,
                "views_used": len(states),
                "termination": termination,
                "steps": steps,
            }
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
            final_ious.append(iou)
            initial_iou = float(steps[0]["iou"])
            best_iou = max(float(step["iou"]) for step in steps)
            initial_ious.append(initial_iou)
            best_ious.append(best_iou)
            peak_to_final_gaps.append(best_iou - iou)
            views_used.append(len(states))
            stop_count += int(termination == "policy_stop")
    values = np.asarray(final_ious, dtype=np.float32)
    initial_values = np.asarray(initial_ious, dtype=np.float32)
    best_values = np.asarray(best_ious, dtype=np.float32)
    peak_gaps = np.asarray(peak_to_final_gaps, dtype=np.float32)
    view_histogram = np.bincount(
        np.asarray(views_used, dtype=np.int64),
        minlength=args.max_views + 1,
    )
    local_summary = {
        "episodes": len(final_ious),
        "final_iou_sum": float(values.sum()),
        "success_at_025_count": int((values >= 0.25).sum()),
        "success_at_050_count": int((values >= 0.50).sum()),
        "success_at_070_count": int((values >= 0.70).sum()),
        "views_used_sum": int(sum(views_used)),
        "policy_stop_count": int(stop_count),
        "initial_iou_sum": float(initial_values.sum()),
        "best_along_iou_sum": float(best_values.sum()),
        "peak_to_final_gap_sum": float(peak_gaps.sum()),
        "peak_is_final_count": int((peak_gaps <= 1e-8).sum()),
        "peak_gap_gt_002_count": int((peak_gaps > 0.02).sum()),
        "peak_acc050_final_fail_count": int(((best_values >= 0.5) & (values < 0.5)).sum()),
        "initial_acc050_fail_count": int((initial_values < 0.5).sum()),
        "initial_acc050_success_count": int((initial_values >= 0.5).sum()),
        "rescue_at_050_count": int(((initial_values < 0.5) & (values >= 0.5)).sum()),
        "harm_at_050_count": int(((initial_values >= 0.5) & (values < 0.5)).sum()),
        "views_histogram": view_histogram.tolist(),
        "elapsed_seconds": time.time() - started,
    }
    shard_summaries = [local_summary]
    if world_size > 1:
        shard_summaries = [None] * world_size
        dist.all_gather_object(shard_summaries, local_summary)
        dist.barrier()
    if rank != 0:
        return None

    total = sum(item["episodes"] for item in shard_summaries)
    summary = {
        "episodes": total,
        "mean_final_iou": sum(item["final_iou_sum"] for item in shard_summaries) / max(total, 1),
        "success_at_025": sum(item["success_at_025_count"] for item in shard_summaries) / max(total, 1),
        "success_at_050": sum(item["success_at_050_count"] for item in shard_summaries) / max(total, 1),
        "success_at_070": sum(item["success_at_070_count"] for item in shard_summaries) / max(total, 1),
        "mean_views_used": sum(item["views_used_sum"] for item in shard_summaries) / max(total, 1),
        "policy_stop_rate": float(stop_count / max(len(final_ious), 1)),
        "mean_initial_iou": sum(item["initial_iou_sum"] for item in shard_summaries) / max(total, 1),
        "best_along_trajectory_miou": sum(item["best_along_iou_sum"] for item in shard_summaries) / max(total, 1),
        "mean_peak_to_final_iou_gap": sum(item["peak_to_final_gap_sum"] for item in shard_summaries) / max(total, 1),
        "peak_is_final_rate": sum(item["peak_is_final_count"] for item in shard_summaries) / max(total, 1),
        "peak_gap_gt_002_rate": sum(item["peak_gap_gt_002_count"] for item in shard_summaries) / max(total, 1),
        "peak_acc050_final_fail_count": sum(item["peak_acc050_final_fail_count"] for item in shard_summaries),
        "rescue_at_050": sum(item["rescue_at_050_count"] for item in shard_summaries) / max(sum(item["initial_acc050_fail_count"] for item in shard_summaries), 1),
        "harm_at_050": sum(item["harm_at_050_count"] for item in shard_summaries) / max(sum(item["initial_acc050_success_count"] for item in shard_summaries), 1),
        "views_histogram": {
            str(view_count): sum(item["views_histogram"][view_count] for item in shard_summaries)
            for view_count in range(1, args.max_views + 1)
        },
        "elapsed_seconds": max(item["elapsed_seconds"] for item in shard_summaries),
        "data_file": dataset.data_file,
        "evaluation_role": "test_selection" if dataset.data_file == "test_MoP.npy" else "validation_selection",
        "distributed_world_size": world_size,
        "rank0_image_cache": image_cache_metrics(image_cache),
        "rank0_image_feature_cache": image_feature_cache_metrics(feature_cache),
    }
    summary["policy_stop_rate"] = (
        sum(item["policy_stop_count"] for item in shard_summaries) / max(total, 1)
    )
    if world_size > 1:
        with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as destination:
            for shard_rank in range(world_size):
                shard_path = output_dir / f"shard_{shard_rank}" / "episodes.jsonl"
                with shard_path.open("r", encoding="utf-8") as source:
                    for line in source:
                        destination.write(line)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def checkpoint_payload(
    model,
    source_payload,
    args,
    global_step,
    epoch,
    epoch_step,
    metrics,
    optimizer=None,
):
    prefixes = policy_head_prefixes(
        "two_head",
        model.policy_state_encoder,
        model.policy_context_features,
    )
    if args.train_scope == "joint_rl":
        prefixes = prefixes + POLICY_PATH_TRUNK_PREFIXES
    policy_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key.startswith(prefixes)
    }
    payload = {
        "policy_state_dict": policy_state,
        "base_weights": checkpoint_reference(source_payload["base_weights"], args.output_dir),
        "policy_arch": "two_head",
        "policy_state_encoder": model.policy_state_encoder,
        "policy_context_features": model.policy_context_features,
        "policy_state_ablation": model.policy_state_ablation,
        "policy_adapter_dropout": source_payload.get("policy_adapter_dropout", 0.1),
        "policy_train_scope": args.train_scope,
        "policy_detach_localization": args.train_scope != "joint_rl",
        "head_lr": args.learning_rate,
        "trunk_lr": args.trunk_learning_rate,
        "stop_threshold": args.eval_stop_threshold,
        "stage": "policy_grpo",
        "selection_metric": args.selection_metric,
        "source_policy_checkpoint": checkpoint_reference(args.policy_checkpoint, args.output_dir),
        "global_step": global_step,
        "epoch": epoch,
        "epoch_step": epoch_step,
        "metrics": metrics,
        "grpo_config": {key: value for key, value in vars(args).items()
                        if key not in {"data_root", "dinov2_path", "clip_path", "output_dir",
                                       "policy_checkpoint", "base_weights", "resume",
                                       "train_scene_ids_file", "eval_scene_ids_file",
                                       "candidate_manifest", "epoch_end_script"}},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return payload


def save_checkpoint(
    path,
    model,
    source_payload,
    args,
    global_step,
    epoch,
    epoch_step,
    metrics,
    optimizer=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model,
            source_payload,
            args,
            global_step,
            epoch,
            epoch_step,
            metrics,
            optimizer,
        ),
        path,
    )


def run_epoch_end_script(script_path, checkpoint_path, epoch, output_dir):
    if not script_path:
        return
    script_path = Path(script_path).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"epoch-end script not found: {script_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"GRPO epoch checkpoint not found: {checkpoint_path}")
    env = os.environ.copy()
    env.update(
        {
            "EPOCH_END_STAGE": "quickrl",
            "EPOCH_END_EPOCH": str(int(epoch)),
            "EPOCH_END_CHECKPOINT": str(checkpoint_path),
            "EPOCH_END_TRAIN_OUTPUT_DIR": str(Path(output_dir).resolve()),
        }
    )
    subprocess.run(["bash", str(script_path)], cwd=PROJECT_ROOT, env=env, check=True)


def build_candidate_index(args):
    """Skip cache loading and best-view bookkeeping when its reward is disabled."""
    if args.best_view_bonus == 0.0:
        return None
    return CandidateGainIndex(
        args.candidate_manifest,
        source_data_path=Path(args.data_root) / args.train_file,
    )


def load_model(args, device):
    payload = torch.load(args.policy_checkpoint, map_location=device, weights_only=False)
    if payload.get("policy_arch") != "two_head" or "policy_state_dict" not in payload:
        raise ValueError("GRPO requires a lightweight two-head SFT policy checkpoint")
    payload["base_weights"] = resolve_base_weights(
        args.policy_checkpoint, payload.get("base_weights"), args.base_weights
    )
    requested_ablation = getattr(args, "policy_state_ablation", "")
    effective_ablation = (
        requested_ablation
        or payload.get("policy_state_ablation", "full")
    )
    model = LAM(
        "dino",
        "sine",
        256,
        256,
        1,
        100,
        [args.q_imgsz, args.q_imgsz],
        device,
        False,
        False,
        False,
        dinov2_path=args.dinov2_path,
        clip_path=args.clip_path,
        policy_action_space_size=55,
        policy_state_encoder=payload.get("policy_state_encoder", "legacy_sum"),
        policy_context_features=payload.get("policy_context_features", "none"),
        policy_adapter_dropout=payload.get("policy_adapter_dropout", 0.1),
        policy_detach_localization=args.train_scope != "joint_rl",
        policy_state_ablation=effective_ablation,
    )
    load_matching_weights(model, payload["base_weights"], device, init_query_from_transformer=True)
    model.load_state_dict(payload["policy_state_dict"], strict=False)
    freeze_stats = freeze_policy_heads(
        model,
        "two_head",
        train_scope=args.train_scope,
        policy_state_encoder=payload.get("policy_state_encoder", "legacy_sum"),
        policy_context_features=payload.get("policy_context_features", "none"),
    )
    model.to(device).eval()
    model.freeze_bn()
    reference_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    payload = dict(payload)
    payload["policy_state_ablation"] = effective_ablation
    return model, payload, reference_parameters, freeze_stats


def append_jsonl(path, payload):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def cuda_memory_metrics(device):
    if device.type != "cuda":
        return {}
    mib = 1024.0 ** 2
    return {
        "cuda_allocated_mib": torch.cuda.memory_allocated(device) / mib,
        "cuda_reserved_mib": torch.cuda.memory_reserved(device) / mib,
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
        "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib,
    }


def image_cache_metrics(image_cache):
    if image_cache is None:
        return {"image_cache_items": 0, "image_cache_max_items": 0}
    if hasattr(image_cache, "stats"):
        return image_cache.stats()
    return {
        "image_cache_items": len(image_cache),
        "image_cache_max_items": 0,
    }


def image_feature_cache_metrics(feature_cache):
    if feature_cache is None:
        return {
            "image_feature_cache_items": 0,
            "image_feature_cache_hits": 0,
            "image_feature_cache_misses": 0,
            "image_feature_cache_deduplicated": 0,
            "image_feature_cache_reuse_rate": 0.0,
        }
    return feature_cache.stats()


def broadcast_trainable_parameters(model, world_size):
    if world_size <= 1:
        return
    for parameter in model.parameters():
        if parameter.requires_grad:
            dist.broadcast(parameter.data, src=0)


def group_log_payload(
    epoch,
    global_step,
    spec,
    trajectories,
    action_advantages,
    update_metrics,
    elapsed,
):
    rewards = [trajectory.reward for trajectory in trajectories]
    flat_advantages = [
        float(value)
        for trajectory_values in action_advantages
        for value in trajectory_values
    ]
    step_rewards = [
        float(value)
        for reward in rewards
        for value in reward.get("step_rewards", ())
    ]
    iou_deltas = [
        float(value)
        for reward in rewards
        for value in reward.get("iou_deltas", ())
    ]
    center_deltas = [
        float(value)
        for reward in rewards
        for value in reward.get("center_deltas", ())
    ]
    peak_gaps = [
        max(trajectory.ious) - trajectory.ious[-1]
        for trajectory in trajectories
    ]
    return {
        "epoch": epoch,
        "global_step": global_step,
        "scene_id": spec.scene_id,
        "drone": spec.drone_path,
        "annotation_index": spec.annotation_index,
        "target_id": spec.target_id,
        "temperature": None,
        "group_rewards": [value["total"] for value in rewards],
        "group_reward_mean": float(np.mean([value["total"] for value in rewards])),
        "group_reward_std": float(np.std([value["total"] for value in rewards])),
        "advantage_assignment": "depthwise_return_to_go",
        "action_returns_to_go": [
            trajectory_action_returns(trajectory) for trajectory in trajectories
        ],
        "action_advantages": [
            [float(value) for value in values] for values in action_advantages
        ],
        "advantages": [
            float(values[0]) if len(values) else 0.0
            for values in action_advantages
        ],
        "action_advantage_mean": float(np.mean(flat_advantages)) if flat_advantages else 0.0,
        "action_advantage_std": float(np.std(flat_advantages)) if flat_advantages else 0.0,
        "zero_action_advantage_rate": float(
            np.mean([abs(value) < 1e-8 for value in flat_advantages])
        ) if flat_advantages else 1.0,
        "views_used": [len(trajectory.state_view_ids) for trajectory in trajectories],
        "terminations": [trajectory.termination for trajectory in trajectories],
        "reward_components_mean": {
            key: float(np.mean([value[key] for value in rewards]))
            for key in (
                "first_iou",
                "relative_iou_gain",
                "extra_view_cost",
                "final_iou",
                "center_progress",
                "best_view_bonus",
                "peak_regret_penalty",
            )
        },
        "localization_observations": {
            "mean_initial_iou": float(
                np.mean([trajectory.ious[0] for trajectory in trajectories])
            ),
            "mean_final_iou": float(
                np.mean([trajectory.ious[-1] for trajectory in trajectories])
            ),
            "mean_best_iou": float(
                np.mean([max(trajectory.ious) for trajectory in trajectories])
            ),
        },
        "best_view_eligible": int(sum(value["best_view_eligible"] for value in rewards)),
        "best_view_hits": int(sum(value["best_view_hits"] for value in rewards)),
        "transition_metrics": {
            "count": len(step_rewards),
            "mean_step_reward": float(np.mean(step_rewards)) if step_rewards else 0.0,
            "profitable_continue_rate": float(np.mean([value > 0.0 for value in step_rewards])) if step_rewards else 0.0,
            "over_continue_rate": float(np.mean([value <= 0.0 for value in step_rewards])) if step_rewards else 0.0,
            "mean_iou_delta": float(np.mean(iou_deltas)) if iou_deltas else 0.0,
            "negative_iou_delta_rate": float(np.mean([value < 0.0 for value in iou_deltas])) if iou_deltas else 0.0,
            "mean_center_delta": float(np.mean(center_deltas)) if center_deltas else 0.0,
            "negative_center_delta_rate": float(np.mean([value < 0.0 for value in center_deltas])) if center_deltas else 0.0,
        },
        "mean_peak_to_final_iou_gap": float(np.mean(peak_gaps)),
        "peak_is_final_rate": float(np.mean([abs(value) < 1e-8 for value in peak_gaps])),
        "update": update_metrics,
        "elapsed_seconds": elapsed,
    }


def main():
    args = parse_args()
    validate_args(args)
    rank, local_rank, world_size = distributed_context()
    is_main = rank == 0
    generation_count = generation_count_for_rank(args.num_generations, world_size, rank)
    if world_size > 1 and args.epoch_end_script:
        raise ValueError(
            "--epoch_end_script is not supported with distributed GRPO; "
            "use the built-in step evaluation"
        )
    worker_seed = args.seed + rank
    seed_everything(worker_seed)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
        torch.set_num_threads(1)

    if is_main:
        with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    **vars(args),
                    "device": str(device),
                    "distributed_world_size": world_size,
                    "rollout_generations_per_rank": [
                        generation_count_for_rank(args.num_generations, world_size, worker_rank)
                        for worker_rank in range(world_size)
                    ],
                    "evaluation_role": "test_selection" if args.eval_file == "test_MoP.npy" else "validation_selection",
                    "test_selection_warning": args.eval_file == "test_MoP.npy",
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        with (output_dir / "command.txt").open("w", encoding="utf-8") as handle:
            handle.write(" ".join(sys.argv) + "\n")

    train_dataset = OnlineEpisodeDataset(
        args.data_root,
        args.train_file,
        args.train_scene_ids_file,
        args.train_scene_ids_key,
        args.q_imgsz,
        args.re_imgsz,
        args.max_train_episodes,
        args.prompt_mode,
        args.seed,
    )
    eval_prompt_mode = args.eval_prompt_mode or args.prompt_mode
    eval_dataset = None
    if args.eval_every_steps > 0:
        eval_dataset = OnlineEpisodeDataset(
            args.data_root,
            args.eval_file,
            args.eval_scene_ids_file,
            args.eval_scene_ids_key or "val_scene_ids",
            args.q_imgsz,
            args.re_imgsz,
            args.eval_max_episodes,
            eval_prompt_mode,
            args.seed,
        )
    optimizer_steps_per_epoch = math.ceil(
        len(train_dataset) / args.episodes_per_optimizer_step
    )
    candidate_index = build_candidate_index(args)
    model, source_payload, reference_parameters, freeze_stats = load_model(args, device)
    optimizer = torch.optim.AdamW(
        policy_optimizer_param_groups(model, args.learning_rate, args.trunk_learning_rate),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.fp16 and device.type == "cuda",
        init_scale=4096.0 if world_size > 1 else 65536.0,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    reward_config = RewardConfig(
        first_iou_weight=args.first_iou_weight,
        gain_weight=args.gain_weight,
        final_iou_weight=args.final_iou_weight,
        view_cost=args.view_cost,
        center_weight=args.center_weight,
        center_delta_clip=args.center_delta_clip,
        best_view_bonus=args.best_view_bonus,
        peak_regret_weight=args.peak_regret_weight,
    )
    state = {
        "global_step": 0,
        "start_epoch": 0,
        "start_epoch_step": 0,
        "best_selection_score": None,
    }
    if args.resume:
        resume = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume["policy_state_dict"], strict=False)
        if "optimizer_state_dict" in resume:
            optimizer.load_state_dict(resume["optimizer_state_dict"])
        state["global_step"] = int(resume.get("global_step", 0))
        state["start_epoch"], state["start_epoch_step"] = resume_epoch_position(
            resume, optimizer_steps_per_epoch
        )
        resumed_best = resume_selection_score(resume, args.selection_metric)
        state["best_selection_score"] = None if resumed_best is None else float(resumed_best)
    broadcast_trainable_parameters(model, world_size)

    if is_main:
        with (output_dir / "model_info.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "train_episodes": len(train_dataset),
                    "train_unique_scenes": len(
                        {spec.scene_id for spec in train_dataset.specs}
                    ),
                    "eval_episodes": len(eval_dataset) if eval_dataset else 0,
                    "eval_unique_scenes": (
                        len({spec.scene_id for spec in eval_dataset.specs})
                        if eval_dataset
                        else 0
                    ),
                    "trainable_parameters": freeze_stats["trainable_params"],
                    "total_parameters": freeze_stats["total_params"],
                    "reference_model_strategy": "fixed reference per rank; rollout shards all-gathered for global advantages and synchronized gradient updates",
                    "best_view_tracking_enabled": candidate_index is not None,
                    "train_scope": args.train_scope,
                    "localization_frozen": args.train_scope == "heads_only",
                    "policy_state_ablation": args.policy_state_ablation,
                    "head_learning_rate": args.learning_rate,
                    "trunk_learning_rate": args.trunk_learning_rate,
                    "advantage_assignment": "depthwise_return_to_go",
                    "reward_config": vars(reward_config),
                    "distributed_world_size": world_size,
                    "num_generations": args.num_generations,
                    "episodes_per_optimizer_step": args.episodes_per_optimizer_step,
                    "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
                    "outer_batch_size": args.outer_batch_size,
                    "image_cache_max_items_per_rank": args.image_cache_max_items,
                    "cache_image_features": args.cache_image_features,
                    "image_feature_cache_mib_per_rank": args.image_feature_cache_mib,
                    "train_prompt_mode": args.prompt_mode,
                    "eval_prompt_mode": eval_prompt_mode,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    groups_log = output_dir / "groups.jsonl"
    eval_log = output_dir / "eval_metrics.jsonl"
    global_step = state["global_step"]
    best_score = state["best_selection_score"]
    latest_metrics = {"selection_metric": args.selection_metric, "best_selection_score": best_score}
    persistent_image_cache = (
        ImageLRUCache(args.image_cache_max_items)
        if args.image_cache_max_items > 0
        else None
    )
    persistent_feature_cache = (
        ImageFeatureCache(args.image_feature_cache_mib)
        if args.cache_image_features and args.image_feature_cache_mib > 0
        else None
    )
    for epoch in range(state["start_epoch"], args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(
            len(train_dataset)
        )[:optimizer_steps_per_epoch]
        start_epoch_step = state["start_epoch_step"] if epoch == state["start_epoch"] else 0
        epoch_order = order[start_epoch_step:]
        iterator = tqdm(
            total=len(epoch_order),
            desc=f"GRPO epoch {epoch + 1}/{args.epochs}",
            disable=not is_main,
        )
        for outer_offset in range(0, len(epoch_order), args.outer_batch_size):
            episode_indices = [
                int(value)
                for value in epoch_order[outer_offset : outer_offset + args.outer_batch_size]
            ]
            actual_outer_batch_size = len(episode_indices)
            outer_image_cache = (
                persistent_image_cache if persistent_image_cache is not None else {}
            )
            outer_feature_cache = (
                persistent_feature_cache
                if persistent_feature_cache is not None
                else (ImageFeatureCache() if args.cache_image_features else None)
            )
            outer_started = time.time()
            local_groups = collect_trajectory_groups(
                model,
                reference_parameters,
                train_dataset,
                episode_indices,
                candidate_index,
                reward_config,
                args,
                device,
                num_generations=generation_count,
                image_cache=outer_image_cache,
                feature_cache=outer_feature_cache,
            )
            rollout_elapsed = time.time() - outer_started
            local_trajectory_groups = [group[1] for group in local_groups]
            outer_shards = [local_trajectory_groups]
            if world_size > 1:
                outer_shards = [None] * world_size
                dist.all_gather_object(outer_shards, local_trajectory_groups)

            for prompt_offset, (spec, local_trajectories, _) in enumerate(local_groups):
                update_started = time.time()
                trajectory_shards = [
                    worker_groups[prompt_offset] for worker_groups in outer_shards
                ]
                trajectories = [
                    trajectory
                    for shard in trajectory_shards
                    for trajectory in shard
                ]
                action_returns = [
                    trajectory_action_returns(trajectory)
                    for trajectory in trajectories
                ]
                action_advantages = depthwise_return_to_go_advantages(
                    action_returns
                )
                local_start = sum(len(shard) for shard in trajectory_shards[:rank])
                local_action_advantages = action_advantages[
                    local_start : local_start + len(local_trajectories)
                ]
                for trajectory, trajectory_advantages in zip(
                    local_trajectories, local_action_advantages
                ):
                    if len(trajectory.actions) != len(trajectory_advantages):
                        raise ValueError("action advantages do not align with trajectory actions")
                    for record, advantage in zip(
                        trajectory.actions, trajectory_advantages
                    ):
                        record.advantage = float(advantage)
                local_records = [
                    record
                    for trajectory in local_trajectories
                    for record in trajectory.actions
                ]
                global_record_count = sum(
                    len(trajectory.actions) for trajectory in trajectories
                )
                nonempty_action_advantages = [
                    values for values in action_advantages if len(values)
                ]
                flat_action_advantages = (
                    torch.cat(nonempty_action_advantages, dim=0)
                    if nonempty_action_advantages
                    else torch.zeros(1)
                )
                update_metrics = update_policy(
                    model,
                    optimizer,
                    scaler,
                    train_dataset,
                    spec,
                    local_records,
                    args,
                    device,
                    global_record_count=global_record_count,
                    distributed_world_size=world_size,
                    skip_zero_advantage=bool(
                        flat_action_advantages.abs().max().item() < 1e-8
                    ),
                    image_cache=outer_image_cache,
                    feature_cache=outer_feature_cache,
                )
                update_elapsed = time.time() - update_started
                global_step += 1
                epoch_step_index = start_epoch_step + outer_offset + prompt_offset
                epoch_step = epoch_step_index + 1
                if is_main:
                    group_payload = group_log_payload(
                        epoch + 1,
                        global_step,
                        spec,
                        trajectories,
                        action_advantages,
                        update_metrics,
                        rollout_elapsed / actual_outer_batch_size + update_elapsed,
                    )
                    group_payload["temperature"] = args.temperature
                    group_payload["distributed_world_size"] = world_size
                    group_payload["outer_batch_size"] = actual_outer_batch_size
                    group_payload["outer_batch_prompt_offset"] = prompt_offset
                    group_payload["outer_batch_rollout_seconds"] = rollout_elapsed
                    group_payload.update(image_cache_metrics(outer_image_cache))
                    group_payload.update(image_feature_cache_metrics(outer_feature_cache))
                    group_payload.update(cuda_memory_metrics(device))
                    append_jsonl(groups_log, group_payload)
                    if global_step % args.log_every_steps == 0:
                        print(json.dumps(group_payload, ensure_ascii=False), flush=True)

                save_due = bool(
                    args.save_every_steps and global_step % args.save_every_steps == 0
                )
                eval_due = bool(
                    eval_dataset is not None
                    and global_step % args.eval_every_steps == 0
                )
                if is_main and (save_due or eval_due):
                    latest_metrics["best_selection_score"] = best_score
                    step_checkpoint = output_dir / f"step_{global_step:07d}_policy_grpo.pth"
                    save_checkpoint(
                        step_checkpoint,
                        model,
                        source_payload,
                        args,
                        global_step,
                        epoch + 1,
                        epoch_step,
                        latest_metrics,
                        optimizer,
                    )
                    save_checkpoint(
                        output_dir / "last_policy_grpo.pth",
                        model,
                        source_payload,
                        args,
                        global_step,
                        epoch + 1,
                        epoch_step,
                        latest_metrics,
                        optimizer,
                    )
                if eval_due:
                    eval_dir = (
                        output_dir.parent
                        / "selection"
                        / output_dir.name
                        / f"step_{global_step:07d}"
                    )
                    summary = evaluate_policy(
                        model,
                        eval_dataset,
                        args,
                        device,
                        eval_dir,
                        rank=rank,
                        world_size=world_size,
                    )
                    if is_main:
                        summary.update(
                            {
                                "epoch": epoch + 1,
                                "epoch_step": epoch_step,
                                "global_step": global_step,
                                "episodes_seen": (
                                    global_step * args.episodes_per_optimizer_step
                                ),
                                "policy_checkpoint": str(step_checkpoint),
                            }
                        )
                        with (eval_dir / "summary.json").open(
                            "w", encoding="utf-8"
                        ) as handle:
                            json.dump(summary, handle, ensure_ascii=False, indent=2)
                        append_jsonl(eval_log, summary)
                        latest_metrics = dict(summary)
                        current_score = selection_score(summary, args.selection_metric)
                        latest_metrics["selection_metric"] = args.selection_metric
                        latest_metrics["best_selection_score"] = (
                            current_score if best_score is None else max(best_score, current_score)
                        )
                        if best_score is None or current_score > best_score:
                            best_score = current_score
                            latest_metrics["best_selection_score"] = best_score
                            save_checkpoint(
                                output_dir / "best_policy_grpo.pth",
                                model,
                                source_payload,
                                args,
                                global_step,
                                epoch + 1,
                                epoch_step,
                                latest_metrics,
                            )
                        save_checkpoint(
                            output_dir / "last_policy_grpo.pth",
                            model,
                            source_payload,
                            args,
                            global_step,
                            epoch + 1,
                            epoch_step,
                            latest_metrics,
                            optimizer,
                        )
                iterator.update(1)
        iterator.close()
        if is_main:
            latest_metrics["best_selection_score"] = best_score
            epoch_checkpoint = output_dir / f"epoch_{epoch + 1:03d}_policy_grpo.pth"
            for checkpoint_path in (output_dir / "last_policy_grpo.pth", epoch_checkpoint):
                save_checkpoint(
                    checkpoint_path,
                    model,
                    source_payload,
                    args,
                    global_step,
                    epoch + 1,
                    optimizer_steps_per_epoch,
                    latest_metrics,
                    optimizer,
                )
            run_epoch_end_script(
                args.epoch_end_script,
                epoch_checkpoint,
                epoch + 1,
                output_dir,
            )
        if world_size > 1:
            dist.barrier()
    if is_main:
        runtime_summary = {
            "status": "complete",
            "global_step": global_step,
            "episodes_seen": global_step * args.episodes_per_optimizer_step,
            "selection_metric": args.selection_metric,
            "best_selection_score": best_score,
            "distributed_world_size": world_size,
            **cuda_memory_metrics(device),
        }
        (output_dir / "runtime_summary.json").write_text(
            json.dumps(runtime_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(runtime_summary, ensure_ascii=False), flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
