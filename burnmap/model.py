"""Step 4 - train / evaluate / apply a pixel classifier.

Default = LightGBM gradient boosting: in a 2026 Sentinel-2 benchmark (github.com/Flavi1P/
burned-area-s2) a per-pixel gradient-boosting model matched or beat a U-Net at 20 m, and an
Otsu cut-off on its probability was the best label-free threshold on unseen fires.

Radar gap-fill: if Sentinel-1 is on, a second, radar-only model is trained. Where clouds or
smoke hide the optical image, the radar model fills the hole - the map has no gaps.

Honest evaluation = leave-one-FIRE-out: train on all fires except one, test on the unseen fire.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import fire_paths
from .features import SAR_FEATURES, otsu
from .rio import read_stack, write_single

PROB_OTSU_RANGE = (0.2, 0.8)
# change features whose whole-scene level shifts with season (same idea as the dNBR offset):
# each is centred on its scene median, per fire, before training and before prediction
CENTRED = ("dNBR", "RdNBR", "RBR", "dNDVI", "dNBR2", "dBAIS2", "dMIRBI", "dB08", "dB12")


def centre(feats, names):
    """Subtract the scene median from every seasonal change feature (in place)."""
    for i, n in enumerate(names):
        if n in CENTRED:
            v = feats[i]
            med = np.nanmedian(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0
            feats[i] = v - np.float32(med)
    return feats


LGBM_DEFAULT = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63,
                "min_child_samples": 20}
# small grid searched with leave-one-fire-out when --tune is given (4 combinations, minutes)
LGBM_GRID = [
    {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20},
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100},
    {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50},
    {"n_estimators": 200, "learning_rate": 0.10, "num_leaves": 127, "min_child_samples": 20},
]


def _new_model(tc, hp=None):
    if tc.get("model", "lgbm") == "lgbm":
        try:
            from lightgbm import LGBMClassifier
            hp = {**LGBM_DEFAULT, **(hp or {})}
            return LGBMClassifier(**hp, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  class_weight="balanced", n_jobs=-1, verbose=-1,
                                  random_state=tc["seed"])
        except ImportError:
            warnings.warn("lightgbm not installed -> Random Forest")
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=tc["n_estimators"],
                                  min_samples_leaf=tc["min_samples_leaf"],
                                  class_weight="balanced_subsample", n_jobs=-1,
                                  random_state=tc["seed"])


def _sample(cfg, rng, max_per_class):
    paths = fire_paths(cfg)
    feats, names, _, _ = read_stack(paths["features"] / "features.tif")
    feats = centre(feats.astype("float32"), names)
    lab_path = paths["labels"] / "labels.tif"
    if not lab_path.exists():
        raise FileNotFoundError(f"{cfg['fire_id']}: no labels - run 'prepare' with a "
                                "reference_perimeter first")
    lab = read_stack(lab_path)[0][0]
    X_all = feats.reshape(len(names), -1).T
    y_all = lab.ravel()
    ok = (y_all >= 0) & np.all(np.isfinite(X_all), axis=1)
    idx = []
    for c in (0, 1):
        ci = np.flatnonzero(ok & (y_all == c))
        if ci.size > max_per_class:
            ci = rng.choice(ci, max_per_class, replace=False)
        idx.append(ci)
    idx = np.concatenate(idx)
    return X_all[idx], y_all[idx], names


def _metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "iou": tp / max(tp + fp + fn, 1), "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1)}


def train(cfgs, out_path, log=print, tune=False):
    """Fits LightGBM on the training fires. Features = those present in EVERY fire (a fire
    without radar simply drops the radar features). Also fits an optical-only model (used
    when a new fire lacks a feature) and a radar-only gap-fill model (if radar is common)."""
    tc = cfgs[0]["train"]
    rng = np.random.default_rng(tc["seed"])
    raw = {}
    for c in cfgs:
        X, y, names = _sample(c, rng, tc["max_samples_per_class"])
        raw[c["fire_id"]] = (X, y, names)
        log(f"  {c['fire_id']}: {int((y == 1).sum()):,} burned / {int((y == 0).sum()):,} "
            "unburned samples")
    names_ref = [n for n in next(iter(raw.values()))[2]
                 if all(n in v[2] for v in raw.values())]
    dropped = sorted({n for v in raw.values() for n in v[2]} - set(names_ref))
    if dropped:
        log(f"  features not in every fire, not used: {dropped}")
    data = {k: (X[:, [nm.index(n) for n in names_ref]], y) for k, (X, y, nm) in raw.items()}
    sar_idx = [i for i, n in enumerate(names_ref) if n in SAR_FEATURES]
    opt_idx = [i for i, n in enumerate(names_ref) if n not in SAR_FEATURES]
    groups = {"all": list(range(len(names_ref)))}
    if sar_idx:
        groups["optical"] = opt_idx
        groups["sar"] = sar_idx
    log(f"  model type: {type(_new_model(tc)).__name__}, {len(names_ref)} features")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def lofo(hp, cols, tag):
        rows = []
        for held in data:
            Xtr = np.vstack([data[k][0][:, cols] for k in data if k != held])
            ytr = np.concatenate([data[k][1] for k in data if k != held])
            m = _new_model(tc, hp).fit(Xtr, ytr)
            rows.append({"held_out_fire": held, "features": tag, **(hp or {}),
                         **_metrics(data[held][1], m.predict(data[held][0][:, cols]))})
        return rows

    best_hp, rows = dict(LGBM_DEFAULT), []
    if len(data) >= 2 and tune and tc.get("model", "lgbm") == "lgbm":
        log("  tuning: each setting scored on fires it never saw (leave-one-fire-out)")
        scores = []
        for hp in LGBM_GRID:
            r = lofo(hp, groups["all"], "all")
            rows += r
            miou = float(np.mean([x["iou"] for x in r]))
            scores.append(miou)
            log(f"    {hp}  mean IoU={miou:.3f}")
        best_hp = LGBM_GRID[int(np.argmax(scores))]
        log(f"  best setting: {best_hp}")
    if len(data) >= 2:
        log("  leave-one-fire-out evaluation (fire never seen in training):")
        for g, cols in groups.items():
            r = lofo(best_hp, cols, g)
            rows += [dict(x, final=True) for x in r]
            for x in r:
                log(f"    {x['held_out_fire']:<22} {g:<7} F1={x['f1']:.3f}  IoU={x['iou']:.3f}")
        pd.DataFrame(rows).to_csv(out_path.with_suffix(".lofo.csv"), index=False)
    else:
        log("  only one fire -> no honest test score. Add a 2nd fire for leave-one-fire-out.")

    X = np.vstack([v[0] for v in data.values()])
    y = np.concatenate([v[1] for v in data.values()])
    models = {g: _new_model(tc, best_hp).fit(X[:, cols], y) for g, cols in groups.items()}
    imp = pd.DataFrame({"feature": names_ref,
                        "importance": models["all"].feature_importances_})
    imp["importance"] = imp["importance"] / max(imp["importance"].sum(), 1e-9)
    imp.sort_values("importance", ascending=False).to_csv(
        out_path.with_suffix(".importance.csv"), index=False)
    joblib.dump({"models": models, "groups": groups, "features": names_ref,
                 "fires": list(data), "type": type(models["all"]).__name__,
                 "hyperparameters": best_hp, "centred": True}, out_path)
    log(f"  model saved: {out_path}")
    return rows


def predict_prob(model_path, features, names, chunk=2_000_000, log=print):
    """Returns (probability map, source map: 1 = main model, 2 = radar-only gap fill).
    Features are matched by NAME, so extra bands in the new fire are ignored; if the fire
    lacks a model feature (e.g. no radar), the optical-only model is used instead."""
    bundle = joblib.load(model_path)
    feats = bundle["features"]
    X = features.reshape(len(names), -1).T
    order = []
    for g, code in (("all", 1), ("optical", 1), ("sar", 2)):
        if g not in bundle["groups"]:
            continue
        need = [feats[i] for i in bundle["groups"][g]]
        if all(n in names for n in need):
            if g == "optical" and order and order[0][0] == "all":
                continue          # main model already usable
            order.append((g, code, [names.index(n) for n in need]))
        elif g == "all":
            log(f"  fire lacks {sorted(set(need) - set(names))} -> optical-only model")
    if not order or order[0][1] != 1:
        raise ValueError(f"this fire lacks the model features {feats}")
    prob = np.full(X.shape[0], np.nan, "float32")
    src = np.zeros(X.shape[0], "uint8")
    for g, code, cols in order:
        ok = np.all(np.isfinite(X[:, cols]), axis=1) & ~np.isfinite(prob)
        idx = np.flatnonzero(ok)
        for s in range(0, idx.size, chunk):
            part = idx[s:s + chunk]
            prob[part] = bundle["models"][g].predict_proba(X[np.ix_(part, cols)])[:, 1]
        src[idx] = code
    shape = features.shape[1:]
    return prob.reshape(shape), src.reshape(shape)


def prob_threshold(prob, setting, log=print):
    if setting != "otsu":
        return float(setting)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t = otsu(prob)
    if not np.isfinite(t):
        return 0.5
    tc = float(np.clip(t, *PROB_OTSU_RANGE))
    log(f"  probability cut-off (Otsu) = {tc:.3f}" + (f" (raw {t:.3f})" if tc != t else ""))
    return tc


def run_predict(cfg, paths, model_path, log=print):
    feats, names, transform, crs = read_stack(paths["features"] / "features.tif")
    feats = centre(feats.astype("float32"), names)
    prob, src = predict_prob(model_path, feats, names, log=log)
    write_single(paths["prediction"] / "burn_probability.tif", prob, transform, crs,
                 "p_burned", nodata=np.nan, dtype="float32")
    write_single(paths["prediction"] / "prediction_source.tif", src, transform, crs,
                 "1_optical_radar_2_radar_only", nodata=0, dtype="uint8")
    thr = prob_threshold(prob, cfg["prob_threshold"], log)
    n_fill = int((src == 2).sum())
    if n_fill:
        log(f"  radar gap-fill: {n_fill * abs(transform.a * transform.e) / 4046.86:,.0f} acres "
            "under cloud/smoke mapped from Sentinel-1 only")
    json.dump({"prob_threshold": thr, "radar_gapfill_pixels": n_fill},
              open(paths["prediction"] / "prediction_meta.json", "w"), indent=2)
    return prob, thr
