"""Весь пайплайн одной командой: python run_pipeline.py

Флаги: --fast (без подбора параметров), --notebooks, --report
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    print(f"\n=== {' '.join(args)}")
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    t0 = time.perf_counter()
    run("-m", "src.collect")
    run("-m", "src.preprocess")
    run("-m", "src.train", *(["--fast"] if "--fast" in sys.argv else []))
    run("-m", "src.evaluate")
    if "--notebooks" in sys.argv:
        for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
            run("-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(nb))
    if "--report" in sys.argv:
        run("-m", "src.report")
    print(f"\nГотово за {time.perf_counter() - t0:.0f} с")


if __name__ == "__main__":
    main()
