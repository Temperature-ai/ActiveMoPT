"""Check the actual training backend, including the no-harm exception."""

from pathlib import Path
import subprocess
import sys


def test_training_objectives():
    training = Path(__file__).resolve().parents[1] / "training"
    code = """
import torch
from LAM.training_func import loss_noharm_rescue
from utils.policy_training import two_head_policy_losses
from RL_Traing.rewards import trajectory_reward

initial = torch.tensor([.5, .4, .2, .9])
final = torch.tensor([.4, .3, .6, .51], requires_grad=True)
expected = (3 * .1 + .1 + .5 * .2) / 4
torch.testing.assert_close(loss_noharm_rescue(final, initial), torch.tensor(expected))
stop = torch.tensor([.2, -.1, .4, -.3], requires_grad=True)
views = torch.randn(4, 54, requires_grad=True)
actions = torch.tensor([54, 1, 4, 54])
terminal = torch.tensor([False, False, False, True])
loss = two_head_policy_losses(stop, views, actions, actions == 54, terminal)["loss"]
expected = (torch.nn.functional.binary_cross_entropy_with_logits(
    stop[:3], (actions[:3] == 54).float()) +
    torch.nn.functional.cross_entropy(views[1:3], actions[1:3]))
torch.testing.assert_close(loss, expected)
loss.backward()
assert stop.grad[-1] == 0
assert views.grad[0].abs().sum() == 0 and views.grad[-1].abs().sum() == 0
reward = trajectory_reward([0, 0, .4, .3], [.5, .3, .2, .1])
torch.testing.assert_close(torch.tensor(reward.step_rewards), torch.tensor([.14, .39, -.11]))
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=training, check=True)


def test_training_budget_and_gpu_batch():
    training = Path(__file__).resolve().parents[1] / "training"
    for gpus, batch in (("0,1,2,3", 4), ("0,1", 8)):
        output = subprocess.check_output([
            sys.executable, "-B", str(training / "pipeline.py"),
            "--root", "/data", "--dinov2", "/dino", "--clip", "/clip",
            "--mopt", "/mopt", "--run", "/unused", "--gpus", gpus, "--dry-run"
        ], text=True)
        assert f"--batch_size {batch}" in output
        assert "--num_generations 32 --episodes_per_optimizer_step 32" in output
        assert "--noharm_eps 0 --noharm_margin 0" in output
        assert "--prompt_mode random" in output
        assert "25-scene chunks" in output
        assert "experiments/merge_oracle_shards.py" in output


def test_four_gpu_adaptation_route():
    training = Path(__file__).resolve().parents[1] / "training"
    output = subprocess.check_output([
        sys.executable, "-B", str(training / "pipeline.py"),
        "--root", "/data", "--dinov2", "/dino", "--clip", "/clip",
        "--mopt", "/mopt", "--run", "/unused", "--gpus", "0,1,2,3",
        "--stages", "adapt", "--adapt-gpus", "4", "--dry-run",
    ], text=True)
    assert "--nproc-per-node 4" in output
    assert "--distributed true" in output
    assert "--local_batch 4" in output
    code = """
import torch
from LAM.LAM import LAM

class Fake:
    def forward_mv(self, *args):
        return "multiview"

assert LAM.forward(Fake(), torch.zeros(1, 2, 3, 4, 4)) == "multiview"
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=training, check=True)


def test_independent_stage_gpu_counts():
    training = Path(__file__).resolve().parents[1] / "training"
    base = [sys.executable, "-B", str(training / "pipeline.py"),
            "--root", "/data", "--dinov2", "/dino", "--clip", "/clip",
            "--mopt", "/mopt", "--run", "/unused", "--gpus", "3,1,2,0", "--dry-run"]
    output = subprocess.check_output(base + ["--adapt-gpus", "2", "--oracle-gpus", "1",
                                            "--sft-gpus", "4", "--grpo-gpus", "2"],
                                     text=True)
    assert "adapt GPUs: 3,1" in output
    assert "oracle GPUs: 3" in output
    assert "sft GPUs: 3,1,2,0" in output
    assert "grpo GPUs: 3,1" in output
    commands = [line for line in output.splitlines() if line.startswith("CUDA_VISIBLE_DEVICES=")]
    for script, gpu_ids, ranks in (("train_adaptor.py", "3,1", 2),
                                    ("train_policy.py", "3,1,2,0", 4),
                                    ("train_grpo.py", "3,1", 2)):
        command = next(line for line in commands if script in line)
        assert command.startswith(f"CUDA_VISIBLE_DEVICES={gpu_ids} ")
        assert f"--nproc-per-node {ranks}" in command
    assert "--batch_size 4" in output
    assert "--num_generations 32 --episodes_per_optimizer_step 32" in output
    failed = subprocess.run(base + ["--gpus", "0,1", "--grpo-gpus", "4"],
                            capture_output=True, text=True)
    assert failed.returncode != 0 and "grpo: requested 4 GPUs" in failed.stderr
