"""Joint STOP/view distribution used by stochastic RL rollouts."""

import torch
import torch.nn.functional as F

from utils.policy_training import mask_invalid_view_logits


def joint_action_log_probs(
    stop_logits,
    view_logits,
    visited,
    available,
    temperature=1.0,
):
    """Return normalized log probabilities for views followed by STOP.

    The two-head SFT policy is interpreted hierarchically:

    ``P(STOP)=sigmoid(stop_logit)`` and
    ``P(view=v)=(1-P(STOP))*softmax(view_logits)[v]``.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if stop_logits.dim() == 2 and stop_logits.shape[1] == 1:
        stop_logits = stop_logits[:, 0]
    if stop_logits.dim() != 1 or stop_logits.shape[0] != view_logits.shape[0]:
        raise ValueError("stop_logits must be [B] or [B, 1]")

    valid_views = ~visited.to(dtype=torch.bool, device=view_logits.device)
    if available is not None:
        valid_views = valid_views & available.to(dtype=torch.bool, device=view_logits.device)
    # ``-1e9`` overflows under FP16 autocast. The smallest finite value of the
    # active dtype is sufficient because its softmax probability is exactly 0.
    mask_value = torch.finfo(view_logits.dtype).min
    masked_views = mask_invalid_view_logits(
        view_logits, visited, available, mask_value=mask_value
    )
    scaled_stop = stop_logits / float(temperature)
    scaled_views = masked_views / float(temperature)
    view_log_probs = F.logsigmoid(-scaled_stop)[:, None] + F.log_softmax(
        scaled_views, dim=-1
    )
    stop_log_probs = F.logsigmoid(scaled_stop)[:, None]
    joint = torch.cat([view_log_probs, stop_log_probs], dim=-1)

    no_valid_view = ~valid_views.any(dim=-1)
    if no_valid_view.any():
        joint = joint.clone()
        joint[no_valid_view, :-1] = -torch.inf
        joint[no_valid_view, -1] = 0.0
    return joint


def sample_joint_actions(log_probs, generator=None):
    probabilities = log_probs.exp()
    actions = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
    selected = log_probs.gather(1, actions[:, None]).squeeze(1)
    entropy = -(probabilities * log_probs.nan_to_num(neginf=0.0)).sum(dim=-1)
    return actions, selected, entropy


def selected_action_log_probs(log_probs, actions):
    return log_probs.gather(1, actions.to(dtype=torch.long)[:, None]).squeeze(1)
