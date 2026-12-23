"""Summarize full SFT and GRPO test coverage for a reproduction run."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--eval-dir", type=Path)
    args = parser.parse_args()
    root = args.eval_dir if args.eval_dir is not None else args.run / "eval"
    rows = []
    for stage in ("sft", "grpo"):
        for dataset, modes, n in (("mop", ("P", "B", "PB", "L", "PL", "BL", "PBL"), 17447),
                                  ("activegeo", ("P", "B", "PB"), 1716)):
            for mode in modes:
                folder = root / stage / dataset / mode
                metrics = json.loads((folder / "metrics.json").read_text())
                ids = [json.loads(line)["id"] for line in (folder / "episodes.jsonl").open()]
                if len(ids) != n or len(set(ids)) != n or metrics["episodes"] != n:
                    raise ValueError(f"Incomplete or duplicate episode coverage: {folder}")
                rows.append(dict(metrics, stage=stage, dataset=dataset, prompt=mode))
    lines = ["# Full reproduction evaluation", "",
             "| Stage | Dataset | Prompt | Targets | mIoU | Acc@0.25 | Acc@0.50 | Avg. Views |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['dataset']} | {r['prompt']} | {r['episodes']} | "
                     f"{r['mIoU']:.4f} | {r['Acc@0.25']:.4f} | {r['Acc@0.50']:.4f} | {r['Avg. Views']:.4f} |")
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
