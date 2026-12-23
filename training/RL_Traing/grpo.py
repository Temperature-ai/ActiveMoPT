"""Small, independently testable GRPO objective helpers."""

import torch


def group_relative_advantages(rewards, epsilon=1e-6):
    """Standardize rewards within one prompt group, as required by GRPO."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.dim() != 1 or rewards.numel() < 2:
        raise ValueError("GRPO requires at least two rewards in a group")
    centered = rewards - rewards.mean()
    std = rewards.std(unbiased=False)
    if float(std) < epsilon:
        return torch.zeros_like(rewards)
    return centered / (std + epsilon)


def depthwise_return_to_go_advantages(action_returns, epsilon=1e-6):
    """Normalize per-action returns among same-prompt rollouts at each depth.

    ``action_returns`` contains one list per sampled trajectory.  A terminal
    STOP action has return zero; a continue action has the return-to-go from its
    resulting transition onward.  Depth-wise normalization lets an early bad
    continuation penalize that action without assigning the same trajectory
    advantage to every earlier action.
    """
    advantages = [torch.zeros(len(values), dtype=torch.float32) for values in action_returns]
    max_depth = max((len(values) for values in action_returns), default=0)
    for depth in range(max_depth):
        owners = [index for index, values in enumerate(action_returns) if depth < len(values)]
        if len(owners) < 2:
            continue
        values = [float(action_returns[index][depth]) for index in owners]
        depth_advantages = group_relative_advantages(values, epsilon=epsilon)
        for owner, advantage in zip(owners, depth_advantages):
            advantages[owner][depth] = advantage
    return advantages


def sampled_kl_penalty(current_log_probs, reference_log_probs):
    """GRPO's non-negative per-action KL estimator."""
    log_ratio = reference_log_probs - current_log_probs
    return torch.exp(log_ratio) - log_ratio - 1.0


def clipped_grpo_loss(
    current_log_probs,
    old_log_probs,
    reference_log_probs,
    advantages,
    clip_epsilon=0.2,
    kl_beta=0.02,
    entropy=None,
    entropy_coefficient=0.0,
):
    if not (
        current_log_probs.shape
        == old_log_probs.shape
        == reference_log_probs.shape
        == advantages.shape
    ):
        raise ValueError("all GRPO tensors must have the same shape")
    ratio = torch.exp(current_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    policy_loss = -torch.minimum(unclipped, clipped).mean()
    kl = sampled_kl_penalty(current_log_probs, reference_log_probs).mean()
    entropy_mean = current_log_probs.new_zeros(()) if entropy is None else entropy.mean()
    loss = policy_loss + float(kl_beta) * kl - float(entropy_coefficient) * entropy_mean
    clip_fraction = ((ratio - 1.0).abs() > clip_epsilon).float().mean()
    return {
        "loss": loss,
        "policy_loss": policy_loss,
        "kl": kl,
        "entropy": entropy_mean,
        "clip_fraction": clip_fraction,
        "ratio_mean": ratio.mean(),
    }
