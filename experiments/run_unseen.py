"""Run every method on the unseen 2025 fires and compare them (one command).

    conda activate burnmap
    python experiments/run_unseen.py

Steps per fire (a failed step does not stop the rest):
  1 setup_unseen_fires.py (official perimeter + config, once)
  2 run.py all       -> download, dNBR (seed-and-grow), perimeter, validation
  3 run.py predict   -> LightGBM probability (model trained on the 7 training fires)
  4 prithvi_run.py zeroshot (prithvi312 env, GPU)
  5 run.py compare   -> 05_validation/methods_comparison_all_fires.md
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRES = ["lee_2025", "turner_gulch_2025"]


def sh(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        print(f"  !! step failed (exit {r.returncode}) - continuing")
    return r.returncode == 0


def main():
    py = sys.executable
    sh([py, "experiments/setup_unseen_fires.py"])
    cfgs = [f"configs/unseen/{f}.yaml" for f in FIRES if (ROOT / f"configs/unseen/{f}.yaml").exists()]
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("conda.bat")
    for c in cfgs:
        sh([py, "run.py", "all", c])
        sh([py, "run.py", "predict", c, "--model", "models/lgbm_training_fires.joblib",
            "--skip-download"])
        if conda:
            sh([conda, "run", "--no-capture-output", "-n", "prithvi312", "python",
                "prithvi_run.py", "zeroshot", c])
        else:
            print("  conda not found -> Prithvi skipped")
    tests = ["configs/pine_gulch_2020.yaml", "configs/first_point_2026.yaml"]
    sh([py, "run.py", "compare", *tests, *cfgs])
    print("\nDone. Table: 05_validation/methods_comparison_all_fires.md")


if __name__ == "__main__":
    main()
