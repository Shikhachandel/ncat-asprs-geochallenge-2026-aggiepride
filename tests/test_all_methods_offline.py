"""Offline test of run_all_methods.py on fake fires (needs torch + terratorch, ~10 min on CPU).
Uses a random-weight Prithvi built from models/prithvi/burn_scars_config.yaml, so Prithvi scores
are meaningless here - it only proves that every step runs and connects.
  python tests/make_synthetic.py && python tests/test_all_methods_offline.py
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import make_synthetic as M  # noqa: E402

M.make("synth_d", 4, 190, 210, 100, 90)
M.make("synth_e", 5, 220, 200, 130, 75)
M.make("synth_f", 6, 200, 205, 110, 85)
tr = ROOT / "configs" / "training_offline"
tr.mkdir(exist_ok=True)
for k in "abdef":
    shutil.copy(ROOT / "configs" / f"synth_{k}.yaml", tr)

import run_all_methods as R  # noqa: E402
R.TEST = ["configs/synth_c.yaml"]
R.env_python = lambda: Path(sys.executable)
R.setup_prithvi_env = lambda: "offline test: this python"
R.glob.glob = (lambda f: (lambda pat: f(pat.replace("configs/training/", "configs/training_offline/")
                                         .replace("configs\\training\\", "configs\\training_offline\\"))))(R.glob.glob)
sys.argv = ["run_all_methods.py", "--epochs", "1", "--skip-finetune"]
R.main()
