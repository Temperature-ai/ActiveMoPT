"""Check that the selected adaptation weights are passed to later stages."""

from pathlib import Path
import subprocess
import sys


def test_adaptation_selection_and_downstream_weights(tmp_path):
    training = Path(__file__).resolve().parents[1] / "training"
    code = '''
from pathlib import Path
import json, os, sys
import pipeline

root = Path(sys.argv[1])
data = root / "data"; data.mkdir()
for name in ("train_MoP.npy", "test_MoP.npy"):
    (data / name).touch()
for name in ("dino", "clip", "init.pth"):
    (root / name).touch()
seen = []
write_best = True
def train(args, script, options, **kwargs):
    assert script == "train_adaptor.py"
    out = Path(options[options.index("--output_dir") + 1])
    (out / "last.pth").write_text("last epoch")
    if write_best:
        (out / "best_eval.pth").write_text("best evaluation")
    assert options[options.index("--eval_best_metric") + 1] == args.adapt_selection_metric
    assert options[options.index("--eval_best_max_samples") + 1] == args.adapt_eval_max_samples
def oracle(args, gpu_ids, shared, localizer, out):
    seen.append(localizer.read_text())
pipeline.command = train
pipeline.generate_oracle = oracle

def execute(name, extra):
    run = root / name
    sys.argv = ["pipeline.py", "--root", str(data), "--dinov2", str(root / "dino"),
        "--clip", str(root / "clip"), "--mopt", str(root / "init.pth"),
        "--run", str(run), "--gpus", "0", "--stages", "adapt", "oracle", *extra]
    pipeline.main()
    assert not Path(os.readlink(run / "adapt/best.pt")).is_absolute()
    return json.loads((run / "pipeline_adapt_oracle.json").read_text())

default = execute("default", [])
assert seen[-1] == "last epoch" and default["adapt_checkpoint"] == "last"
best = execute("best", ["--adapt-checkpoint", "best_eval", "--adapt-selection-metric", "miou",
                        "--adapt-eval-max-samples", "-1"])
assert seen[-1] == "best evaluation" and best["adapt_selection_metric"] == "miou"
assert best["adapt_eval_max_samples"] == -1
write_best = False
try:
    execute("missing", ["--adapt-checkpoint", "best_eval"])
except FileNotFoundError as error:
    assert "best_eval.pth" in str(error)
else:
    raise AssertionError("Missing best_eval weights silently fell back to the last epoch")
'''
    subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=training, check=True)
