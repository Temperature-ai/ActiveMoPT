"""Entry point for the paper-aligned training implementation."""

from pathlib import Path
import subprocess
import sys


def launch(arguments):
    pipeline = Path(__file__).resolve().parents[1] / "training" / "pipeline.py"
    subprocess.run([sys.executable, "-B", str(pipeline), *arguments], check=True)
