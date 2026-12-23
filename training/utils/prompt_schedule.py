"""Generate repeatable validation modalities without changing training RNG."""

import json
import os
import random
from pathlib import Path

MODALITIES = ("point", "box", "text")


def generate_prompt_schedule(count, seed=11):
    if count < 1:
        raise ValueError("Prompt count must be positive")
    rng = random.Random(seed)
    return [rng.sample(MODALITIES, rng.randint(1, len(MODALITIES))) for _ in range(count)]


def validation_prompt_schedule(count):
    """Load a generated schedule if requested, otherwise generate it in memory."""
    path = os.environ.get("ACTIVEMOPT_VALIDATION_PROMPTS")
    if not path:
        seed = int(os.environ.get("ACTIVEMOPT_VALIDATION_PROMPT_SEED", "11"))
        return generate_prompt_schedule(count, seed)
    schedule = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(schedule, list) or len(schedule) < count:
        raise ValueError(f"Validation prompt schedule must contain at least {count} entries")
    for row in schedule:
        if (not isinstance(row, list) or not row
                or any(not isinstance(token, str) or token not in MODALITIES for token in row)
                or len(set(row)) != len(row)):
            raise ValueError("Each validation entry must be a nonempty subset of point, box, text")
    return schedule[:count]
