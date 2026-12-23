"""Check generated validation schedules and movable checkpoint dependencies."""

from pathlib import Path
import subprocess
import sys


TRAINING = Path(__file__).resolve().parents[1] / "training"


def run_backend(code, tmp_path):
    subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=TRAINING, check=True)


def test_generated_validation_schedule(tmp_path):
    run_backend('''
import json, os, random, subprocess, sys
from pathlib import Path
from utils.prompt_schedule import generate_prompt_schedule, validation_prompt_schedule
from utils.dataloader import LAMDataset
from utils.dataloader_scence import LAMDataset_Scence

root = Path(sys.argv[1])
random.seed(123)
state = random.getstate()
schedule = generate_prompt_schedule(12, 11)
assert random.getstate() == state
assert schedule == generate_prompt_schedule(12, 11)
assert schedule != generate_prompt_schedule(12, 12)
output = root / "schedule.json"
subprocess.run([sys.executable, "-B", "../scripts/generate_validation_prompts.py",
                "--count", "12", "--seed", "11", "--output", str(output)], check=True)
assert json.loads(output.read_text()) == schedule
os.environ["ACTIVEMOPT_VALIDATION_PROMPTS"] = str(output)
assert validation_prompt_schedule(4) == schedule[:4]
rows = [{"satellite_image_path": "a.jpg", "annotations": []},
        {"satellite_image_path": "b.jpg", "annotations": []}]
single = LAMDataset(str(root), rows, [512,512], [512,512], 1, False, True, "random")
scene = LAMDataset_Scence(str(root), rows, [512,512], [512,512], 4, False, True, "random")
assert single.val_prompts_list == scene.val_prompts_list == schedule[:2]
output.write_text('[["invalid"]]')
try:
    validation_prompt_schedule(1)
except ValueError:
    pass
else:
    raise AssertionError("Invalid modalities were accepted")
os.environ.pop("ACTIVEMOPT_VALIDATION_PROMPTS")
assert validation_prompt_schedule(12) == schedule
assert not Path("validation_prompts.json").exists()
''', tmp_path)


def test_saved_checkpoints_survive_run_move(tmp_path):
    run_backend('''
from pathlib import Path
from types import SimpleNamespace
import os, shutil, sys, torch
import train_policy
from RL_Traing.train_grpo import checkpoint_payload
from pipeline import link_checkpoint
from utils.checkpoint_paths import resolve_base_weights

base = Path(sys.argv[1]); run = base / "run"
for name in ("adapt", "sft", "grpo"):
    (run / name).mkdir(parents=True)
torch.save({"value": torch.tensor([7])}, run / "adapt/last.pth")
link_checkpoint(run / "adapt/last.pth", run / "adapt/best.pt", False)
sys.argv = ["train_policy.py", "--policy_manifests", str(run / "oracle/manifest.pkl"),
            "--weights", str(run / "adapt/best.pt"), "--output_dir", str(run / "sft"),
            "--policy_arch", "two_head", "--policy_state_encoder", "adapter",
            "--policy_context_features", "localization"]
args = train_policy.parse_args()
model = torch.nn.Module(); model.policy_stop_head = torch.nn.Linear(1,1)
model.policy_state_encoder = "adapter"; model.policy_context_features = "localization"
model.policy_state_ablation = "full"
sft = train_policy.policy_checkpoint(model, args, 1, {})
assert not Path(sft["base_weights"]).is_absolute()
torch.save(sft, run / "sft/epoch.pth")
link_checkpoint(run / "sft/epoch.pth", run / "sft/best.pt", False)
rl_args = SimpleNamespace(train_scope="heads_only", output_dir=str(run / "grpo"),
    learning_rate=1e-5, trunk_learning_rate=1e-5, eval_stop_threshold=.5,
    selection_metric="acc25", policy_checkpoint=str(run / "sft/best.pt"),
    data_root=str(base / "private_data"))
source = dict(sft, base_weights=resolve_base_weights(run / "sft/best.pt", sft["base_weights"]))
rl = checkpoint_payload(model, source, rl_args, 1, 1, 1, {})
assert not Path(rl["base_weights"]).is_absolute()
assert "data_root" not in rl["grpo_config"]
torch.save(rl, run / "grpo/epoch.pth")
link_checkpoint(run / "grpo/epoch.pth", run / "grpo/best.pt", False)
moved = base / "other_parent/moved_run"; moved.parent.mkdir()
shutil.move(str(run), moved)
assert not run.exists()
for stage in ("sft", "grpo"):
    path = moved / stage / "best.pt"
    assert not Path(os.readlink(path)).is_absolute()
    payload = torch.load(path, weights_only=True)
    localizer = resolve_base_weights(path, payload["base_weights"])
    assert torch.load(localizer, weights_only=True)["value"].item() == 7
    assert resolve_base_weights(path, "/missing/adapt/best.pt") == str(moved / "adapt/best.pt")
    assert resolve_base_weights(path, "/missing/file.pth", moved / "adapt/last.pth") == str(moved / "adapt/last.pth")
try:
    resolve_base_weights(moved / "grpo/best.pt", "/missing/file.pth")
except FileNotFoundError as error:
    assert "--base_weights" in str(error)
else:
    raise AssertionError("Missing localizer was accepted")
''', tmp_path)


def test_policy_selection_metrics_and_resume(tmp_path):
    run_backend('''
from utils.checkpoint_selection import selection_score, resume_selection_score

rows = [dict(mean_final_iou=.26, success_at_025=1., success_at_050=0.),
        dict(mean_final_iou=.45, success_at_025=.5, success_at_050=.5)]
assert max(range(2), key=lambda i: selection_score(rows[i], "miou")) == 1
assert max(range(2), key=lambda i: selection_score(rows[i], "acc25")) == 0
assert max(range(2), key=lambda i: selection_score(rows[i], "acc50")) == 1
assert resume_selection_score({"metrics":{"best_mean_final_iou":.45}}, "miou") == .45
assert resume_selection_score({"selection_metric":"acc25", "metrics":{"best_selection_score":1.}}, "acc25") == 1.
try:
    resume_selection_score({"selection_metric":"miou"}, "acc25")
except ValueError:
    pass
else:
    raise AssertionError("Resume silently changed selection criteria")
''', tmp_path)


def test_sft_selection_obeys_requested_metric(tmp_path):
    run_backend('''
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pipeline

base = Path(sys.argv[1]); data = base / "data"; data.mkdir()
np.save(data / "val_MoP.npy", [{"satellite_image_path":"scene", "annotations":[{},{}]}])
def fake_command(args, script, options, **kwargs):
    output = Path(options[options.index("--output_dir") + 1]); output.mkdir(parents=True)
    values = [.26,.26] if "epoch_001" in str(output) else [.9,0.]
    rows = [dict(target_id=str(i), final_iou=v, views_used=1) for i,v in enumerate(values)]
    (output / "episodes.jsonl").write_text("".join(json.dumps(row)+"\\n" for row in rows))
pipeline.command = fake_command
for metric, expected_epoch in (("acc25",1),("miou",2),("acc50",2)):
    args = SimpleNamespace(fixed_sft_epoch=None, run=base / metric, root=data,
        selection_file="val_MoP.npy", dry_run=False, sft_epochs=2,
        serial_selection_eval=False, cuda_memory_fraction=.72, sft_selection_metric=metric)
    selected = pipeline.select_sft(args, ["0"], [])
    assert selected.name == f"ep{expected_epoch:03d}_policy_head.pth"
    metadata = json.loads((args.run / "selection/sft/selected.json").read_text())
    assert metadata["selection_metric"] == metric
''', tmp_path)


def test_resume_capped_rollout_with_multiline_progress(tmp_path):
    run_backend('''
import json, sys
from pathlib import Path
import numpy as np
import torch
from experiments import policy_closed_loop_rollout as ref

root = Path(sys.argv[1]); output = root / "eval"; output.mkdir()
np.save(root / "val_MoP.npy", [{"satellite_image_path":"scene.jpg",
    "drone_image_path":"image-01.jpeg", "annotations":[{},{},{}]}])
episodes = [dict(target_id=f"val_MoP.npy:0:{i}", final_iou=.5, views_used=1,
                 termination="policy_stop") for i in range(2)]
(output / "episodes.jsonl").write_text("".join(json.dumps(row)+"\\n" for row in episodes))
(output / "steps.jsonl").write_text(json.dumps({"target_id":episodes[0]["target_id"]})+"\\n")
(output / "progress.json").write_text(json.dumps(
    {"completed_target_ids":[row["target_id"] for row in episodes]}, indent=2))
torch.cuda.is_available = lambda: False
ref.load_policy_model = lambda *args: (object(), {"base_weights":"../adapt/best.pt"})
def unexpected(*args, **kwargs):
    raise AssertionError("A completed or excluded target was evaluated again")
ref.run_episode = unexpected
sys.argv = ["evaluate.py", "--policy_checkpoint", "unused.pth", "--data_root", str(root),
    "--data_file", "val_MoP.npy", "--serial-eval", "--max_episodes_per_scenario", "2",
    "--output_dir", str(output)]
ref.main()
summary = json.loads((output / "summary.json").read_text())
assert summary["unique_target_episodes"] == 2
assert summary["base_weights"] == "../adapt/best.pt"
''', tmp_path)
