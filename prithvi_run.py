"""Prithvi-EO-2.0 BurnScars - run in the separate `prithvi` conda env (PyTorch + TerraTorch).

  python prithvi_run.py check                                   # GPU + packages + weights
  python prithvi_run.py zeroshot configs/pine_gulch_2020.yaml configs/first_point_2026.yaml
  python prithvi_run.py finetune --train configs/training/*.yaml \
                                 --test configs/pine_gulch_2020.yaml configs/first_point_2026.yaml

Needs `python run.py prepare ...` (burnmap env) first: it reads 01_raw/s2_post.tif and, for
fine-tuning, the training fires' labels.tif. Writes prediction/prithvi_probability.tif
(zero-shot) and prediction/prithvi_ft_probability.tif (fine-tuned); `python run.py compare`
then scores them next to dNBR and LightGBM.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from datetime import datetime
from pathlib import Path

from burnmap import prithvi
from burnmap.config import fire_paths, load_config, log_dir

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "prithvi"
FT_WEIGHTS = MODEL_DIR / "prithvi_burnscars_finetuned.pt"


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self("=" * 70)
        self(f"{datetime.now():%Y-%m-%d %H:%M:%S}  prithvi_run.py {' '.join(sys.argv[1:])}")

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def expand(items):
    out = []
    for a in items or []:
        hits = sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
        out += [h for h in hits if not Path(h).name.startswith("_")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["check", "zeroshot", "finetune"])
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--train", nargs="*", help="fires with official perimeters (fine-tune)")
    ap.add_argument("--test", nargs="*", help="fires to map with the fine-tuned model")
    ap.add_argument("--val", default=None, help="fire_id held out to pick the best epoch")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    log = Logger(log_dir() / "pipeline.log")
    t0 = time.time()

    ck, cf = prithvi.ensure_weights(MODEL_DIR, log)
    if a.command == "check":
        import torch
        log(f"  torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        net, means, stds, dev = prithvi.load_model(cf, ck, a.device, log=log)
        import numpy as np
        x = np.random.default_rng(0).uniform(0, 0.3, (6, 600, 700)).astype("float32")
        p = prithvi.predict_stack(net, x, means, stds, dev, log=log)
        log(f"  test prediction OK, shape {p.shape}, mean p {np.nanmean(p):.3f}")
        log("PRITHVI CHECK OK")
        return

    if a.command == "zeroshot":
        net, means, stds, dev = prithvi.load_model(cf, ck, a.device, log=log)
        for c in expand(a.configs):
            cfg = load_config(c)
            log(f"== {cfg['fire_id']}  [Prithvi zero-shot]")
            prithvi.run_predict(cfg, fire_paths(cfg), net, means, stds, dev,
                                "prithvi_probability.tif", log)
    else:
        train = [load_config(c) for c in expand(a.train)]
        test = [load_config(c) for c in expand(a.test)]
        clash = {c["fire_id"] for c in train} & {c["fire_id"] for c in test}
        if clash:
            sys.exit(f"test fire(s) {clash} are also in --train: that is leakage. Remove them.")
        net, means, stds, dev = prithvi.load_model(cf, ck, a.device, log=log)
        if dev == "cpu":
            log("  WARNING: no GPU -> fine-tuning will be very slow")
        tiles = prithvi.training_tiles(train, log=log)
        if len(tiles) < 2:
            sys.exit("need at least 2 training fires with labels")
        val = a.val or max(tiles, key=lambda k: len(tiles[k][0]))
        if val not in tiles:
            sys.exit(f"--val {val} has no tiles; choose one of {list(tiles)}")
        prithvi.finetune(net, tiles, val, means, stds, dev, FT_WEIGHTS, a.epochs, a.lr, log=log)
        for cfg in test:
            log(f"== {cfg['fire_id']}  [Prithvi fine-tuned]")
            prithvi.run_predict(cfg, fire_paths(cfg), net, means, stds, dev,
                                "prithvi_ft_probability.tif", log)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
