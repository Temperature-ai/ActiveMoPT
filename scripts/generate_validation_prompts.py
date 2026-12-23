"""Generate a seeded modality schedule for random-modality validation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from utils.prompt_schedule import generate_prompt_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--count", type=int, help="Number of validation entries")
    source.add_argument("--data-file", type=Path, help="Trusted MoP-UAV NPY or JSONL manifest")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = args.count
    if args.data_file:
        if args.data_file.suffix == ".npy":
            import numpy as np
            count = len(np.load(args.data_file, allow_pickle=True))
        elif args.data_file.suffix == ".jsonl":
            with args.data_file.open(encoding="utf-8") as stream:
                count = sum(1 for line in stream if line.strip())
        else:
            parser.error("--data-file must be a trusted .npy or .jsonl manifest")
    if count < 1:
        parser.error("The validation entry count must be positive")
    schedule = generate_prompt_schedule(count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(schedule, stream)
        stream.write("\n")
    print(f"Generated {count} validation entries with seed {args.seed}: {args.output}")


if __name__ == "__main__":
    main()
