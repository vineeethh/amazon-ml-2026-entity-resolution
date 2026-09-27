"""Test-set decoy correction (density ratio between train and test candidate pairs).

The test pools hold ~1.1 more S2/S3 records per S1 than train, mostly near-copies of a business
(same name and street with a shifted house number, or a changed / added name word). Train has such
decoys too, 4-8x more rarely, so a model fitted on train over-trusts them (leaderboard 0.893 vs
lockbox 0.977). A classifier that tells train pairs from test pairs (countries present in both)
gives d(x) = test pairs per S1 / train pairs per S1 at pair features x. If the true matches per S1
are the same in both sets (the noise-only slices - numbers added or dropped - have equal rates),
the extra pairs are all non-matches and
    p_test(match | x) = p_train(match | x) / d(x)
    train negatives need weight  w0(x) = d + (d - 1) * p / (1 - p)   to reach the test density.
Used for variant 1 (old model, p / d) and for the retrained model2 (weights, see model.train).
"""
import json

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from . import config as C
from . import io_utils as io

# pair similarities only: counts, ranks and name_freq also move with the pool size, not only with decoys
FEATS = ["nm_ratio", "nm_tset", "nm_tsort", "nm_partial", "nn_tset", "ns_jw", "ns_partial", "key_tset",
         "dba_tset", "ad_tset", "ad_tsort", "an_ratio", "num_tset", "num_jacc", "first_eq", "legal_eq",
         "cand_domain", "cand_native", "cand_dba", "s1_addr_empty", "cand_addr_empty", "ntok_s1",
         "ntok_cand", "emb_cos", "src_s3", "num_rel", "first_kset", "first_sdiff", "first_absdiff", "first_reldiff", "first_lev",
         "first_affix", "nm_add", "nm_drop"]
D_MIN, D_MAX = 1.0, 30.0
N_SAMPLE = 4_000_000          # pairs per side for the classifier
PATH = C.WORK / "model_shift"
_booster = None


def _sample(split, countries, n, seed, extra=()):
    """About n pairs drawn uniformly from the countries' feature files, and the total pair count."""
    files = [io.feat_path(split, c) for c in countries]
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    frac = min(1.0, n / total)
    rng = np.random.default_rng(seed)
    parts = []
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=2_000_000, columns=FEATS + list(extra)):
            df = pl.from_arrow(b).select(FEATS + list(extra))
            parts.append(df.filter(pl.Series(rng.random(df.height) < frac)))
    return pl.concat(parts), total


def _n_s1(split, countries):
    return sum(pl.scan_parquet(io.norm_path(split, "s1", c)).select(pl.len()).collect().item()
               for c in countries)


def _X(df):
    return df.select(FEATS).to_numpy().astype(np.float32)


def fit():
    import lightgbm as lgb
    both = sorted(set(io.countries("train")) & set(io.countries("test")))
    tr, n_tr = _sample("train", both, N_SAMPLE, 1, extra=("label",))
    te, n_te = _sample("test", both, N_SAMPLE, 2)
    s1_tr, s1_te = _n_s1("train", both), _n_s1("test", both)
    print(f"  shift: countries {both}; train {n_tr:,} pairs / {s1_tr:,} S1, test {n_te:,} pairs / {s1_te:,} S1; "
          f"sampled {tr.height:,} + {te.height:,}")
    X = np.vstack([_X(tr), _X(te)])
    y = np.r_[np.zeros(tr.height), np.ones(te.height)]
    params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=500,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
                  seed=C.SEED, num_threads=C.N_JOBS)
    m = lgb.train(params, lgb.Dataset(X, y, feature_name=FEATS, free_raw_data=True), 300)
    del X
    # classifier odds -> ratio of pairs-per-S1 densities
    const = (tr.height / te.height) * (n_te / n_tr) * (s1_tr / s1_te)
    PATH.mkdir(parents=True, exist_ok=True)
    m.save_model(str(PATH / "shift.txt"))
    raw = _odds(m.predict(_X(tr), num_threads=C.N_JOBS)) * const
    pos = tr["label"].to_numpy() == 1
    med = float(np.median(raw[pos]))
    # anchor: true matches keep d = 1 at the median (the assumption above); guard against nonsense
    const = const / med if 0.5 < med < 2.0 else const
    json.dump({"const": const, "median_pos_before": med, "features": FEATS, "countries": both},
              open(PATH / "shift.json", "w"))
    global _booster
    _booster = None
    d_tr = ratio(tr)
    d_te = ratio(te)
    print(f"  shift: median raw d on train matches {med:.3f} (anchored to 1); "
          f"mean d: train matches {d_tr[pos].mean():.2f}, train non-matches {d_tr[~pos].mean():.2f}, "
          f"test pairs {d_te.mean():.2f}")
    rel = te.select("num_rel").with_columns(pl.Series("d", d_te)).group_by("num_rel").agg(
        pl.len().alias("pairs"), pl.col("d").mean().round(2).alias("mean_d"),
        (pl.col("d") > 2).mean().round(3).alias("share_d_gt_2")).sort("num_rel")
    print("  shift: test pairs by house-number relation (0 none, 1 same, 2 adds, 3 drops, 4 conflict/first same, 5 first differs)")
    print(rel)
    imp = sorted(zip(FEATS, m.feature_importance("gain")), key=lambda t: -t[1])
    print("  shift: top features:", ", ".join(a for a, _ in imp[:10]))


def _odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return p / (1 - p)


def ratio(df):
    """d(x) for the rows of a feature frame, clipped to [D_MIN, D_MAX]."""
    import lightgbm as lgb
    global _booster
    if _booster is None:
        meta = json.load(open(PATH / "shift.json"))
        _booster = (lgb.Booster(model_file=str(PATH / "shift.txt")), meta["const"])
    m, const = _booster
    return np.clip(_odds(m.predict(_X(df), num_threads=C.N_JOBS)) * const, D_MIN, D_MAX).astype(np.float32)


def available():
    return (PATH / "shift.json").exists()
