"""Resolve checkpoint dependencies relative to the checkpoint being loaded."""

import os
from pathlib import Path


def checkpoint_reference(path, directory):
    """Store a file reference relative to its checkpoint directory."""
    if not path:
        return ""
    return os.path.relpath(Path(path).expanduser().absolute(), Path(directory).absolute())


def resolve_base_weights(policy_checkpoint, reference, override=None):
    """Accept portable references and explicit overrides for existing weights."""
    checkpoint = Path(policy_checkpoint).expanduser().absolute()
    if override:
        candidates = [Path(override).expanduser()]
    elif reference:
        path = Path(reference).expanduser()
        if path.is_absolute():
            # A relocated run may contain weights saved with absolute metadata.
            candidates = []
            if path.parent.name == "adapt":
                candidates.append(checkpoint.parent.parent / "adapt" / path.name)
            candidates.append(path)
        else:
            candidates = [checkpoint.parent / path]
    else:
        candidates = []
    for path in candidates:
        if path.is_file():
            return str(path.absolute())
    raise FileNotFoundError(
        "Cannot locate the adapted localizer. Keep adapt/ with the policy "
        "checkpoint, or pass --base_weights /path/to/localizer.pth."
    )
