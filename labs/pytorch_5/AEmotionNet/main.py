"""Compatibility entry point for Task 6. The old STPNet is kept for the benchmark only."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "pytorch" / "AEmotionNet"
    sys.path.insert(0,str(folder))
    runpy.run_path(str(folder/"main.py"),run_name="__main__")
