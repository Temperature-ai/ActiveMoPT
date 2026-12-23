import torch
import torch.nn.functional as F


POLICY_STATE_ABLATIONS = (
    "full",
    "no_explicit_localization_context",
    "stale_localization_state",
    "no_history",
    "stale_localization_state_no_history",
)


def policy_state_ablation_flags(name):
    """Resolve the three independently controlled policy-state signal groups."""
    if name not in POLICY_STATE_ABLATIONS:
        raise ValueError(
            f"Unknown policy state ablation {name!r}; expected one of "
            f"{POLICY_STATE_ABLATIONS}"
        )
    return {
        "dynamic_localization": name
        not in ("stale_localization_state", "stale_localization_state_no_history"),
        "explicit_localization_context": name
        != "no_explicit_localization_context",
        "acquisition_history": name
        not in ("no_history", "stale_localization_state_no_history"),
    }


def mask_visited_logits(logits, visited, available=None, mask_value=-1e4):
    """Mask visited or unavailable UAV view actions while leaving STOP unmasked."""
    if logits.dim() != 2:
        raise ValueError(f"logits must be [B, action_space], got {tuple(logits.shape)}")
    if visited.dim() != 2:
        raise ValueError(f"visited must be [B, num_views], got {tuple(visited.shape)}")
    if logits.shape[0] != visited.shape[0]:
        raise ValueError("logits and visited batch sizes do not match")
    if logits.shape[1] != visited.shape[1] + 1:
        raise ValueError("action space must be num_views + STOP")
    if available is not None and available.shape != visited.shape:
        raise ValueError("available and visited must have the same shape")

    masked = logits.clone()
    invalid = visited.to(dtype=torch.bool, device=logits.device)
    if available is not None:
        invalid = invalid | ~available.to(dtype=torch.bool, device=logits.device)
    masked[:, : visited.shape[1]] = masked[:, : visited.shape[1]].masked_fill(
        invalid,
        mask_value,
    )
    return masked


def mask_invalid_view_logits(logits, visited, available=None, mask_value=-1e4):
    """Mask visited or unavailable logits for a view-only action head."""
    if logits.dim() != 2:
        raise ValueError(f"logits must be [B, num_views], got {tuple(logits.shape)}")
    if visited.dim() != 2:
        raise ValueError(f"visited must be [B, num_views], got {tuple(visited.shape)}")
    if logits.shape != visited.shape:
        raise ValueError("view logits and visited must have the same shape")
    if available is not None and available.shape != visited.shape:
        raise ValueError("available and visited must have the same shape")

    invalid = visited.to(dtype=torch.bool, device=logits.device)
    if available is not None:
        invalid = invalid | ~available.to(dtype=torch.bool, device=logits.device)
    return logits.masked_fill(invalid, mask_value)


def two_head_action_predictions(
    stop_logits,
    view_logits,
    visited,
    available,
    stop_action_id,
    stop_threshold=0.5,
):
    """Compose policy actions from an independent STOP head and masked view head."""
    if stop_logits.dim() == 2 and stop_logits.shape[1] == 1:
        stop_logits = stop_logits[:, 0]
    if stop_logits.dim() != 1 or stop_logits.shape[0] != view_logits.shape[0]:
        raise ValueError("stop logits must have shape [B] or [B, 1]")
    masked_view_logits = mask_invalid_view_logits(view_logits, visited, available)
    view_predictions = masked_view_logits.argmax(dim=1)
    valid_views = ~visited.to(dtype=torch.bool, device=view_logits.device)
    if available is not None:
        valid_views = valid_views & available.to(dtype=torch.bool, device=view_logits.device)
    stop_predictions = (stop_logits.sigmoid() >= stop_threshold) | ~valid_views.any(dim=1)
    actions = torch.where(
        stop_predictions,
        torch.full_like(view_predictions, int(stop_action_id)),
        view_predictions,
    )
    return actions, stop_predictions, view_predictions


def policy_loss_mask(is_environment_terminal, stop_training_mode):
    if stop_training_mode == "single_class":
        return torch.ones_like(is_environment_terminal, dtype=torch.bool)
    if stop_training_mode == "policy_only":
        return ~is_environment_terminal
    raise ValueError(f"Unknown stop training mode: {stop_training_mode}")


def two_head_policy_losses(
    stop_logits,
    view_logits,
    targets,
    is_stop,
    is_environment_terminal,
    view_loss_weight=1.0,
):
    """Compute independently normalized STOP and non-STOP view losses."""
    if stop_logits.dim() == 2 and stop_logits.shape[1] == 1:
        stop_logits = stop_logits[:, 0]
    if stop_logits.dim() != 1:
        raise ValueError("stop logits must have shape [B] or [B, 1]")
    batch_size = stop_logits.shape[0]
    if view_logits.dim() != 2 or view_logits.shape[0] != batch_size:
        raise ValueError("view logits must have shape [B, num_views]")
    if any(tensor.shape[0] != batch_size for tensor in (targets, is_stop, is_environment_terminal)):
        raise ValueError("two-head loss inputs must share the same batch size")

    stop_learn_mask = ~is_environment_terminal.to(dtype=torch.bool)
    view_learn_mask = ~is_stop.to(dtype=torch.bool) & stop_learn_mask

    if stop_learn_mask.any():
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_logits[stop_learn_mask],
            is_stop[stop_learn_mask].to(dtype=stop_logits.dtype),
        )
    else:
        stop_loss = stop_logits.sum() * 0.0

    if view_learn_mask.any():
        view_loss = F.cross_entropy(view_logits[view_learn_mask], targets[view_learn_mask])
    else:
        view_loss = view_logits.sum() * 0.0

    return {
        "loss": stop_loss + float(view_loss_weight) * view_loss,
        "stop_loss": stop_loss,
        "view_loss": view_loss,
        "stop_learn_mask": stop_learn_mask,
        "view_learn_mask": view_learn_mask,
    }


def dense_gain_policy_losses(
    stop_logits,
    view_scores,
    candidate_gains,
    candidate_valid_mask,
    is_stop,
    is_environment_terminal,
    is_single_success,
    *,
    include_ranking=False,
    gain_derived_stop=False,
    ranking_weight=0.5,
    temperature=0.05,
    stop_gain_threshold=0.015,
    view_loss_weight=1.0,
):
    """Train view scores from dense Oracle gains and optionally derive STOP labels.

    Invalid, unavailable, visited, and unrecorded candidates must already be
    excluded by ``candidate_valid_mask``. Environment terminal rows never
    supervise STOP. Immediate single-view successes remain valid STOP examples
    even though the Oracle generator does not enumerate their candidates.
    """
    if stop_logits.dim() == 2 and stop_logits.shape[1] == 1:
        stop_logits = stop_logits[:, 0]
    if stop_logits.dim() != 1:
        raise ValueError("stop logits must have shape [B] or [B, 1]")
    if view_scores.shape != candidate_gains.shape or view_scores.shape != candidate_valid_mask.shape:
        raise ValueError("view scores, candidate gains, and candidate mask must share [B, V]")
    batch_size = stop_logits.shape[0]
    if view_scores.shape[0] != batch_size:
        raise ValueError("dense gain loss inputs must share the same batch size")
    if any(tensor.shape[0] != batch_size for tensor in (is_stop, is_environment_terminal, is_single_success)):
        raise ValueError("dense gain STOP inputs must share the same batch size")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    valid = candidate_valid_mask.to(dtype=torch.bool, device=view_scores.device)
    valid = valid & torch.isfinite(candidate_gains)
    view_learn_mask = valid.any(dim=1)
    valid_candidate_count = valid.sum()
    if valid.any():
        gain_loss = F.smooth_l1_loss(view_scores[valid], candidate_gains[valid])
        gain_mae = (view_scores[valid] - candidate_gains[valid]).abs().mean()
    else:
        gain_loss = view_scores.sum() * 0.0
        gain_mae = view_scores.sum() * 0.0

    ranking_losses = []
    ranking_row_mask = valid.sum(dim=1) >= 2
    if include_ranking:
        for row in ranking_row_mask.nonzero(as_tuple=False).flatten():
            row_valid = valid[row]
            target_prob = F.softmax(candidate_gains[row, row_valid] / float(temperature), dim=0)
            pred_log_prob = F.log_softmax(view_scores[row, row_valid] / float(temperature), dim=0)
            ranking_losses.append(F.kl_div(pred_log_prob, target_prob, reduction="sum"))
    if ranking_losses:
        ranking_loss = torch.stack(ranking_losses).mean()
    else:
        ranking_loss = view_scores.sum() * 0.0

    best_gain = torch.full(
        (batch_size,),
        float("nan"),
        dtype=candidate_gains.dtype,
        device=candidate_gains.device,
    )
    if view_learn_mask.any():
        safe_gains = candidate_gains.masked_fill(~valid, float("-inf"))
        best_gain[view_learn_mask] = safe_gains[view_learn_mask].max(dim=1).values
    if gain_derived_stop:
        stop_targets = torch.zeros_like(stop_logits)
        stop_targets[view_learn_mask] = (
            best_gain[view_learn_mask] <= float(stop_gain_threshold)
        ).to(dtype=stop_logits.dtype)
        stop_targets[is_single_success.to(dtype=torch.bool)] = 1.0
        stop_learn_mask = ~is_environment_terminal.to(dtype=torch.bool) & (
            view_learn_mask | is_single_success.to(dtype=torch.bool)
        )
    else:
        stop_targets = is_stop.to(dtype=stop_logits.dtype)
        stop_learn_mask = ~is_environment_terminal.to(dtype=torch.bool)

    if stop_learn_mask.any():
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_logits[stop_learn_mask],
            stop_targets[stop_learn_mask],
        )
    else:
        stop_loss = stop_logits.sum() * 0.0

    view_loss = gain_loss + (float(ranking_weight) * ranking_loss if include_ranking else 0.0)
    masked_scores = view_scores.masked_fill(~valid, float("-inf"))
    selected = masked_scores.argmax(dim=1)
    selected_gain = torch.full_like(best_gain, float("nan"))
    candidate_regret = torch.full_like(best_gain, float("nan"))
    ranking_correct = torch.zeros_like(stop_logits, dtype=torch.bool)
    if view_learn_mask.any():
        rows = view_learn_mask.nonzero(as_tuple=False).flatten()
        selected_gain[rows] = candidate_gains[rows, selected[rows]]
        candidate_regret[rows] = best_gain[rows] - selected_gain[rows]
        oracle_best = candidate_gains.masked_fill(~valid, float("-inf")).argmax(dim=1)
        ranking_correct[rows] = selected[rows].eq(oracle_best[rows])

    return {
        "loss": stop_loss + float(view_loss_weight) * view_loss,
        "stop_loss": stop_loss,
        "view_loss": view_loss,
        "gain_loss": gain_loss,
        "ranking_loss": ranking_loss,
        "gain_mae": gain_mae,
        "stop_targets": stop_targets,
        "stop_learn_mask": stop_learn_mask,
        "view_learn_mask": view_learn_mask,
        "ranking_row_mask": ranking_row_mask,
        "valid_candidate_count": valid_candidate_count,
        "best_gain": best_gain,
        "selected_gain": selected_gain,
        "candidate_regret": candidate_regret,
        "ranking_correct": ranking_correct,
    }


POLICY_PATH_TRUNK_PREFIXES = (
    "input_proj.",
    "transform_query.",
    "transform_new_query.",
    "transformer.",
)

POLICY_ADAPTER_PREFIXES = (
    "policy_query_norm.",
    "policy_sat_norm.",
    "policy_query_proj.",
    "policy_sat_proj.",
    "policy_fusion.",
)

POLICY_CONTEXT_PREFIXES = (
    "policy_context_norm.",
    "policy_context_proj.",
    "policy_last_view_embed.",
)


def policy_head_prefixes(policy_arch="single_head", policy_state_encoder="legacy_sum", policy_context_features="none"):
    if policy_arch == "single_head":
        prefixes = ("policy_visited_proj.", "policy_action_head.")
    elif policy_arch == "two_head":
        prefixes = (
            "policy_visited_proj.",
            "policy_stop_head.",
            "policy_view_head.",
        )
    else:
        raise ValueError(f"Unknown policy architecture: {policy_arch}")
    if policy_state_encoder == "adapter":
        prefixes += POLICY_ADAPTER_PREFIXES
        if policy_context_features == "localization":
            prefixes += POLICY_CONTEXT_PREFIXES
        elif policy_context_features != "none":
            raise ValueError(f"Unknown policy context features: {policy_context_features}")
    elif policy_state_encoder != "legacy_sum":
        raise ValueError(f"Unknown policy state encoder: {policy_state_encoder}")
    return prefixes


def freeze_policy_heads(
    model,
    policy_arch="single_head",
    train_scope="heads_only",
    policy_state_encoder="legacy_sum",
    policy_context_features="none",
):
    if train_scope in ("policy_path", "joint_rl") and policy_arch != "two_head":
        raise ValueError(f"{train_scope} requires two_head policy architecture")
    if train_scope == "policy_path" and policy_state_encoder == "adapter":
        raise ValueError("adapter state encoder requires heads_only to protect localization")
    head_prefixes = policy_head_prefixes(
        policy_arch,
        policy_state_encoder,
        policy_context_features,
    )
    if train_scope == "heads_only":
        trainable_prefixes = head_prefixes
    elif train_scope in ("policy_path", "joint_rl"):
        trainable_prefixes = head_prefixes + POLICY_PATH_TRUNK_PREFIXES
    else:
        raise ValueError(f"Unknown policy train scope: {train_scope}")
    total_params = 0
    frozen_params = 0
    trainable_params = 0
    trainable_names = []
    trainable_head_names = []
    trainable_trunk_names = []
    frozen_names = []

    for name, param in model.named_parameters():
        total_params += param.numel()
        if name.startswith(trainable_prefixes):
            param.requires_grad = True
            trainable_params += param.numel()
            trainable_names.append(name)
            if name.startswith(head_prefixes):
                trainable_head_names.append(name)
            else:
                trainable_trunk_names.append(name)
        else:
            param.requires_grad = False
            frozen_params += param.numel()
            frozen_names.append(name)

    return {
        "total_params": total_params,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "trainable_names": trainable_names,
        "trainable_head_names": trainable_head_names,
        "trainable_trunk_names": trainable_trunk_names,
        "frozen_names": frozen_names,
    }


def policy_optimizer_param_groups(model, head_lr, trunk_lr):
    """Split trainable policy parameters into head and lower-LR trunk groups."""
    head_prefixes = (
        "policy_visited_proj.",
        "policy_action_head.",
        "policy_stop_head.",
        "policy_view_head.",
        *POLICY_ADAPTER_PREFIXES,
        *POLICY_CONTEXT_PREFIXES,
    )
    head_params = []
    trunk_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(head_prefixes):
            head_params.append(parameter)
        else:
            trunk_params.append(parameter)
    if not head_params:
        raise ValueError("Policy optimizer requires at least one trainable head parameter")

    groups = [{"params": head_params, "lr": float(head_lr), "group_name": "policy_heads"}]
    if trunk_params:
        groups.append({"params": trunk_params, "lr": float(trunk_lr), "group_name": "policy_trunk"})
    return groups


def freeze_policy_head_only(model):
    """Backward-compatible wrapper for the original single-head policy experiment."""
    return freeze_policy_heads(model, "single_head")
