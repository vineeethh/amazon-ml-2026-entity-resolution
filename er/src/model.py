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


def _fit(X, y, feats, Xv=None, yv=None, rounds=None):
    import lightgbm as lgb
    mono = [1 if f in MONOTONE_UP else 0 for f in feats]
    params = dict(C.LGB_PARAMS, monotone_constraints=mono, num_threads=C.N_JOBS)
    dtr = lgb.Dataset(X, y, feature_name=feats, free_raw_data=True)
    if Xv is not None:
        dv = lgb.Dataset(Xv, yv, reference=dtr)
        return lgb.train(params, dtr, C.LGB_ROUNDS, valid_sets=[dv],
                         callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
    return lgb.train(params, dtr, rounds)


def train(loco=False):
    df = load_train()
    feats = feature_names(df)
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy()
    fold = df["fold"].to_numpy()
    dev, lock = fold >= 0, fold == -1
    oof = np.full(len(df), np.nan, dtype=np.float32)
    iters = []
    for k in range(C.N_FOLDS):
        tr, va = dev & (fold != k), fold == k
        m = _fit(X[tr], y[tr], feats, X[va], y[va])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        iters.append(m.best_iteration)
        print(f"  fold {k}: best_iter={m.best_iteration} valid_rows={va.sum():,}")
    rounds = int(np.mean(iters) * 1.1) + 1
    final = _fit(X[dev], y[dev], feats, rounds=rounds)
    lockp = final.predict(X[lock])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[dev], y[dev])
    final.save_model(str(C.WORK / "model" / "lgb.txt"))
    pickle.dump(iso, open(C.WORK / "model" / "iso.pkl", "wb"))
    json.dump({"features": feats, "rounds": rounds}, open(C.WORK / "model" / "meta.json", "w"))
    keep = ["s1_id", "cand_id", "country", "fold", "label"]
    p_all = np.where(dev, oof, 0.0).astype(np.float32)
    p_all[lock] = lockp
    out = df.select(keep).with_columns(pl.Series("p_raw", p_all), pl.Series("p", iso.predict(p_all)))
    out.write_parquet(C.WORK / "model" / "train_preds.parquet")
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
    iso = pickle.load(open(C.WORK / "model" / "iso.pkl", "rb"))
    out = df.select("s1_id", "cand_id", "country", "fold", "label").with_columns(
        pl.Series("p", iso.predict(np.nan_to_num(p))), pl.Series("ok", ~np.isnan(p)))
    out.filter(pl.col("ok")).drop("ok").write_parquet(C.WORK / "model" / "loco_preds.parquet")


def predict(df):
    import lightgbm as lgb
    meta = json.load(open(C.WORK / "model" / "meta.json"))
    m = lgb.Booster(model_file=str(C.WORK / "model" / "lgb.txt"))
    iso = pickle.load(open(C.WORK / "model" / "iso.pkl", "rb"))
    for f in meta["features"]:
        if f not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float32).alias(f))
    X = df.select(meta["features"]).to_numpy().astype(np.float32)
    return iso.predict(m.predict(X, num_threads=C.N_JOBS))
