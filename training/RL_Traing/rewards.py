"""Marginal-utility trajectory rewards for policy GRPO training.

Every added view is compared with the best localization state that existed
*before* that view was added.  A new best receives positive reward, a regression
receives negative reward, and merely recovering an old best receives no reward.
The same best-so-far rule is applied to centre distance while IoU remains zero.
"""

from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class RewardConfig:
    first_iou_weight: float = 0.0
    gain_weight: float = 1.0
    final_iou_weight: float = 0.0
    view_cost: float = 0.01
    center_weight: float = 3.0
    center_delta_clip: float = 0.05
    best_view_bonus: float = 0.0
    peak_regret_weight: float = 0.0
    zero_iou_epsilon: float = 1e-8


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    first_iou: float
    relative_iou_gain: float
    extra_view_cost: float
    final_iou: float
    center_progress: float
    best_view_bonus: float
    peak_regret_penalty: float
    raw_first_iou: float
    raw_relative_iou_gain: float
    raw_final_iou: float
    raw_center_progress: float
    iou_deltas: tuple
    center_deltas: tuple
    step_rewards: tuple
    returns_to_go: tuple
    extra_views: int
    best_view_hits: int
    best_view_eligible: int

    def to_dict(self):
        return asdict(self)


def zero_iou_center_progress(
    ious: Sequence[float],
    center_distances: Sequence[float],
    epsilon: float = 1e-8,
    delta_clip: Optional[float] = None,
) -> float:
    """Sum signed progress relative to the best prior zero-IoU centre."""
    if len(ious) != len(center_distances):
        raise ValueError("ious and center_distances must have identical lengths")
    if not ious:
        return 0.0
    if delta_clip is not None and delta_clip <= 0:
        raise ValueError("delta_clip must be positive when supplied")
    best_iou = float(ious[0])
    best_distance = float(center_distances[0])
    progress = 0.0
    for index in range(1, len(ious)):
        current_iou = float(ious[index])
        current_distance = float(center_distances[index])
        if abs(best_iou) <= epsilon and abs(current_iou) <= epsilon:
            delta = best_distance - current_distance
            if delta_clip is not None:
                delta = max(-delta_clip, min(delta_clip, delta))
            progress += delta
        best_iou = max(best_iou, current_iou)
        best_distance = min(best_distance, current_distance)
    return progress


def trajectory_reward(
    ious: Sequence[float],
    center_distances: Sequence[float],
    best_view_flags: Iterable[Optional[bool]] = (),
    best_view_eligible: int = 0,
    config: RewardConfig = RewardConfig(),
) -> RewardBreakdown:
    """Compute the document-aligned scalar reward for one complete trajectory.

    ``best_view_flags`` is empty when the optional candidate cache is disabled;
    otherwise it contains one ``True``/``False``/``None`` value per added view,
    with ``None`` denoting an ineligible cache miss.
    """
    if not ious:
        raise ValueError("a trajectory must contain at least its first-view IoU")
    if len(ious) != len(center_distances):
        raise ValueError("ious and center_distances must have identical lengths")
    if config.view_cost < 0:
        raise ValueError("view_cost must be non-negative")
    if config.peak_regret_weight < 0:
        raise ValueError("peak_regret_weight must be non-negative")
    if config.first_iou_weight != 0.0 or config.final_iou_weight != 0.0:
        raise ValueError("first/final IoU are observations only and cannot add reward")

    first = float(ious[0])
    final = float(ious[-1])
    extra_views = len(ious) - 1
    if config.center_delta_clip <= 0:
        raise ValueError("center_delta_clip must be positive")

    flags = list(best_view_flags)
    if len(flags) not in (0, len(ious) - 1):
        raise ValueError("best_view_flags must be empty or align with added views")
    if not flags:
        flags = [None] * (len(ious) - 1)
    eligible = sum(value is not None for value in flags)
    if int(best_view_eligible) != eligible:
        raise ValueError("best_view_eligible does not match supplied eligible flags")
    best_hits = sum(value is True for value in flags)

    best_iou = first
    best_distance = float(center_distances[0])
    iou_deltas = []
    center_deltas = []
    step_rewards = []
    for index in range(1, len(ious)):
        current_iou = float(ious[index])
        current_distance = float(center_distances[index])
        iou_delta = current_iou - best_iou
        center_delta = 0.0
        if abs(best_iou) <= config.zero_iou_epsilon and abs(current_iou) <= config.zero_iou_epsilon:
            center_delta = best_distance - current_distance
            center_delta = max(
                -config.center_delta_clip,
                min(config.center_delta_clip, center_delta),
            )
        best_bonus = config.best_view_bonus if flags[index - 1] is True else 0.0
        step_reward = (
            config.gain_weight * iou_delta
            - config.view_cost
            + config.center_weight * center_delta
            + best_bonus
        )
        iou_deltas.append(float(iou_delta))
        center_deltas.append(float(center_delta))
        step_rewards.append(float(step_reward))
        best_iou = max(best_iou, current_iou)
        best_distance = min(best_distance, current_distance)

    # Credit the terminal peak-to-final regression to the last CONTINUE action.
    # STOP itself still has zero return.  This preserves the established
    # per-action RTG semantics while making "found a good state, then left it"
    # more expensive than an ordinary marginal regression.
    peak_to_final_regret = max(0.0, best_iou - final)
    peak_regret_penalty = -config.peak_regret_weight * peak_to_final_regret
    if step_rewards:
        step_rewards[-1] += peak_regret_penalty

    returns_to_go = []
    running_return = 0.0
    for step_reward in reversed(step_rewards):
        running_return += step_reward
        returns_to_go.append(float(running_return))
    returns_to_go.reverse()

    first_component = config.first_iou_weight * first
    relative_gain = sum(iou_deltas)
    gain_component = config.gain_weight * relative_gain
    cost_component = -config.view_cost * extra_views
    final_component = config.final_iou_weight * final
    center_progress = sum(center_deltas)
    center_component = config.center_weight * center_progress
    best_component = config.best_view_bonus * best_hits
    regret_component = peak_regret_penalty
    total = sum(step_rewards)
    return RewardBreakdown(
        total=float(total),
        first_iou=float(first_component),
        relative_iou_gain=float(gain_component),
        extra_view_cost=float(cost_component),
        final_iou=float(final_component),
        center_progress=float(center_component),
        best_view_bonus=float(best_component),
        peak_regret_penalty=float(regret_component),
        raw_first_iou=first,
        raw_relative_iou_gain=float(relative_gain),
        raw_final_iou=final,
        raw_center_progress=float(center_progress),
        iou_deltas=tuple(iou_deltas),
        center_deltas=tuple(center_deltas),
        step_rewards=tuple(step_rewards),
        returns_to_go=tuple(returns_to_go),
        extra_views=extra_views,
        best_view_hits=best_hits,
        best_view_eligible=int(best_view_eligible),
    )
