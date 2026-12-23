"""Validate component coverage before transferring pretrained weights."""

import torch


def load_weights(model, path, component):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = raw.get("policy_state_dict", raw.get("model", raw))
    state = {k.removeprefix("module."): v for k, v in state.items()}
    expected = set(model.state_dict())
    policy = {k for k in expected if k.startswith("policy_")}
    required = {
        "policy": policy,
        "localizer": expected - policy,
        "full": expected,
        "mopt": {
            k for k in expected - policy if not k.startswith("transform_new_query.")
        },
    }[component]
    missing = required - state.keys()
    if missing:
        raise ValueError(f"Incomplete {component} weights: {sorted(missing)[:4]}")
    model.load_state_dict({k: state[k] for k in required}, strict=False)
    if component == "mopt":
        model.transform_new_query.load_state_dict(model.transform_query.state_dict())
