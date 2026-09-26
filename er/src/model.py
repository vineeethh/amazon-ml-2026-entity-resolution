"""LightGBM pair classifier.
 - out-of-fold (OOF) predictions on the dev part of the train sample (folds 0..N-1)
 - final model on all dev rows, honest predictions on the lockbox (fold -1)
 - isotonic calibration fitted on OOF
 - optional leave-one-country-out check (stand-in for unseen France)
"""
import json
import pickle

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from . import config as C
from . import io_utils as io
from .features import feature_names

# lightgbm is imported inside _fit/predict, not here: src.run imports this module for every stage,
# and on macOS lightgbm's libomp next to torch's segfaults the torch search in `embed`.

# the score may only go up when these similarities go up (robustness for unseen France)
MONOTONE_UP = {"nm_ratio", "nm_tset", "nm_tsort", "nn_tset", "ns_jw", "key_tset", "ad_tset",
               "ad_tsort", "an_ratio", "num_tset", "num_jacc", "emb_cos", "blk_score"}


def load_train():
    parts = [pl.read_parquet(io.feat_path("train", c)) for c in io.countries("train")]
    return pl.concat(parts, how="diagonal_relaxed")


def _fit(X, y, feats, Xv=None, yv=None, rounds=None, w=None, wv=None):
    import lightgbm as lgb
    mono = [1 if f in MONOTONE_UP else 0 for f in feats]
    params = dict(C.LGB_PARAMS, monotone_constraints=mono, num_threads=C.N_JOBS)
    dtr = lgb.Dataset(X, y, weight=w, feature_name=feats, free_raw_data=True)
    if Xv is not None:
        dv = lgb.Dataset(Xv, yv, weight=wv, reference=dtr)
        return lgb.train(params, dtr, C.LGB_ROUNDS, valid_sets=[dv],
                         callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
    return lgb.train(params, dtr, rounds)


def shift_weights(df, y):
    """Weights that give the train non-matches the test-set decoy density (see shift.py):
    matches 1, non-matches w0 = d + (d - 1) * p / (1 - p), p from the original model (work/model)."""
    from . import shift
    d = np.concatenate([shift.ratio(b) for b in df.iter_slices(2_000_000)])
    p = np.concatenate([predict(b, C.WORK / "model") for b in df.iter_slices(2_000_000)])
    p = np.clip(p, 0.01, 0.99)
    w = np.where(y == 1, 1.0, np.clip(d + (d - 1) * p / (1 - p), 1.0, 50.0)).astype(np.float32)
    neg = y == 0
    print(f"  shift weights: non-matches mean {w[neg].mean():.2f}, share > 2: {(w[neg] > 2).mean():.3f}, "
          f"max {w.max():.1f}; weighted non-match/match ratio {w[neg].sum() / max((~neg).sum(), 1):.2f} "
          f"(unweighted {neg.sum() / max((~neg).sum(), 1):.2f})")
    return w


def train(loco=False, use_shift=False):
    df = load_train()
    feats = feature_names(df)
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy()
    w = shift_weights(df, y) if use_shift else np.ones(len(df), dtype=np.float32)
    fold = df["fold"].to_numpy()
    dev, lock = fold >= 0, fold == -1
    oof = np.full(len(df), np.nan, dtype=np.float32)
    iters = []
    print(f"  training on {len(feats)} features: {', '.join(feats)}")
    for k in range(C.N_FOLDS):
        tr, va = dev & (fold != k), fold == k
        m = _fit(X[tr], y[tr], feats, X[va], y[va], w=w[tr], wv=w[va])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
        print(f"  fold {k}: best_iter={m.best_iteration} valid_rows={va.sum():,}")
    rounds = int(np.mean(iters) * 1.1) + 1
    final = _fit(X[dev], y[dev], feats, rounds=rounds, w=w[dev])
    lockp = final.predict(X[lock])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[dev], y[dev], sample_weight=w[dev])
    final.save_model(str(C.MODEL_DIR / "lgb.txt"))
    pickle.dump(iso, open(C.MODEL_DIR / "iso.pkl", "wb"))
    json.dump({"features": feats, "rounds": rounds}, open(C.MODEL_DIR / "meta.json", "w"))
    keep = ["s1_id", "cand_id", "country", "fold", "label"]
    p_all = np.where(dev, oof, 0.0).astype(np.float32)
    p_all[lock] = lockp
    out = df.select(keep).with_columns(pl.Series("p_raw", p_all), pl.Series("p", iso.predict(p_all)))
    out.write_parquet(C.MODEL_DIR / "train_preds.parquet")
    imp = sorted(zip(feats, final.feature_importance("gain")), key=lambda t: -t[1])
    print("  top features (gain):", ", ".join(f"{a}" for a, _ in imp[:15]))
    if loco:
        loco_preds(df, X, y, dev, feats, rounds)


def loco_preds(df, X, y, dev, feats, rounds):
    """Train on one country's dev rows, predict the other's (proxy for unseen France)."""
    ctry = df["country"].to_numpy()
    p = np.full(len(df), np.nan, dtype=np.float32)
    for c in np.unique(ctry):
        tr, te = dev & (ctry != c), dev & (ctry == c)
        if tr.sum() == 0 or te.sum() == 0:
            continue
        m = _fit(X[tr], y[tr], feats, rounds=rounds)
        p[te] = m.predict(X[te])
        print(f"  LOCO: trained without {c!r}, predicted {te.sum():,} rows")
    iso = pickle.load(open(C.MODEL_DIR / "iso.pkl", "rb"))
    out = df.select("s1_id", "cand_id", "country", "fold", "label").with_columns(
        pl.Series("p", iso.predict(np.nan_to_num(p))), pl.Series("ok", ~np.isnan(p)))
    out.filter(pl.col("ok")).drop("ok").write_parquet(C.MODEL_DIR / "loco_preds.parquet")


_loaded = {}


def predict(df, model_dir=None):
    import lightgbm as lgb
    d = model_dir or C.MODEL_DIR
    if d not in _loaded:                     # load once: predict runs slice by slice
        _loaded[d] = (json.load(open(d / "meta.json")), lgb.Booster(model_file=str(d / "lgb.txt")),
                      pickle.load(open(d / "iso.pkl", "rb")))
    meta, m, iso = _loaded[d]
    for f in meta["features"]:
        if f not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float32).alias(f))
    X = df.select(meta["features"]).to_numpy().astype(np.float32)
    return iso.predict(m.predict(X, num_threads=C.N_JOBS))
