"""Round 3: stacked matcher for the test decoys (leaderboard: v2 0.941, lockbox 0.975).

stage 1   XGBoost on the GPU (LightGBM on CPU if XGBoost fails) over all pair features, 5-fold
          out-of-fold on the train-sample dev folds, test-like weights on non-matches (shift.py)
ce        cross-encoder score for the uncertain pairs (ce.py)
stage 2   XGBoost over stage-1 p1, the cross-encoder score and group features that compare each
          candidate with the other candidates of its S1 (true copies agree on house number and
          name; a decoy is the odd one out) and with the other S1s of the same record.
          Trained on folds 2-4, where the cross-encoder score is out-of-sample.
no-match  per-S1 probability of having no match at all (any match there scores 0)
rule      chosen on a test-like estimate: macro F0.5 on the train sample with every predicted
          non-match counted with its decoy weight w (more decoys in test = more such errors)
France    self-training: confident France predictions as pseudo-labels, stage 2 refit (unvalidated)
Outputs: output_s1, output_s2, output_s2fr (each with matching_results.tsv + candidate_pairs.tsv)
and work/stack/report.txt.
"""
import json
import os
import shutil
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression

from . import config as C
from . import decide
from . import io_utils as io
from . import shift
from .features import DECOY_K, feature_names
from .model import MONOTONE_UP, load_train

STACK = C.WORK / "stack"
REPORT = STACK / "report.txt"
BACKEND = {"name": None}      # "xgb" (GPU) or "lgb" (CPU fallback), decided at the first fit
XGB_DEVICE = os.environ.get("ER_XGB_DEVICE", "cuda")

S2_BASE = ["emb_cos", "num_rel", "first_kset", "first_sdiff", "first_absdiff", "first_reldiff", "first_lev", "first_affix",
           "nm_add", "nm_drop", "same_first_cnt", "agree_first_cnt", "nm_tset", "nm_ratio", "ad_tset", "num_jacc",
           "num_tset", "ns_jw", "key_tset", "n_cand_s1", "n_s1_cand", "src_s3", "cand_domain", "cand_native",
           "cand_dba", "s1_addr_empty", "cand_addr_empty", "name_freq", "blk_score", "blk_rrank",
           "nm_add_lf", "nm_drop_lf", "nm_swap_sim"]
KEYS = ["s1_id", "cand_id", "src", "cf", "cn", "cfn"]
SIB = ["g_up_of_strong", "g_down_of_strong", "g_strong_same_name_num"]
# the last run picked t1=0.3 (the grid minimum) in both stages, so the grid reaches further both ways
RULES = ([{"method": "thr", "t1": a, "t2": b} for a in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
          for b in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
         + [{"method": "bestk", "floor": f} for f in (0.05, 0.1, 0.2)])
TAUS = [None, 0.5, 0.6, 0.7, 0.8, 0.9]


def say(msg):
    print(msg, flush=True)
    STACK.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(msg + "\n")


# ---------------------------------------------------------------- learner: XGBoost GPU, LightGBM CPU fallback
class Fitted:
    def __init__(self, kind, m, n):
        self.kind, self.m, self.n = kind, m, n

    def predict(self, X):
        if self.kind == "xgb":
            return self.m.inplace_predict(X, iteration_range=(0, self.n))
        return self.m.predict(X, num_iteration=self.n, num_threads=C.N_JOBS)


def _fit_xgb(X, y, w, feats, Xv, yv, wv, rounds, lr, mono):
    import xgboost as xgb
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=XGB_DEVICE,
                  learning_rate=lr, max_depth=8, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
                  reg_lambda=1.0, max_bin=256, seed=C.SEED, nthread=C.N_JOBS, verbosity=1)
    if mono:
        params["monotone_constraints"] = "(" + ",".join(str(m) for m in mono) + ")"
    dtr = xgb.QuantileDMatrix(X, y, weight=w, feature_names=feats)
    if Xv is not None:
        dv = xgb.QuantileDMatrix(Xv, yv, weight=wv, ref=dtr, feature_names=feats)
        b = xgb.train(params, dtr, 3000, evals=[(dv, "valid")], early_stopping_rounds=100, verbose_eval=False)
        return Fitted("xgb", b, b.best_iteration + 1)
    b = xgb.train(params, dtr, rounds)
    return Fitted("xgb", b, rounds)


def _fit_lgb(X, y, w, feats, Xv, yv, wv, rounds, lr, mono):
    import lightgbm as lgb
    params = dict(C.LGB_PARAMS, learning_rate=lr, num_threads=C.N_JOBS)
    if mono:
        params["monotone_constraints"] = mono
    dtr = lgb.Dataset(X, y, weight=w, feature_name=feats, free_raw_data=True)
    if Xv is not None:
        dv = lgb.Dataset(Xv, yv, weight=wv, reference=dtr)
        b = lgb.train(params, dtr, 3000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
        return Fitted("lgb", b, b.best_iteration)
    b = lgb.train(params, dtr, rounds)
    return Fitted("lgb", b, rounds)


def fit(X, y, w, feats, Xv=None, yv=None, wv=None, rounds=None, lr=0.05, mono=None):
    if BACKEND["name"] in (None, "xgb"):
        try:
            m = _fit_xgb(X, y, w, feats, Xv, yv, wv, rounds, lr, mono)
            if BACKEND["name"] is None:
                say(f"  learner: XGBoost ({XGB_DEVICE})")
            BACKEND["name"] = "xgb"
            return m
        except Exception as e:           # no xgboost / no CUDA: same model family on CPU
            if BACKEND["name"] == "xgb":
                raise
            say(f"  learner: XGBoost failed ({type(e).__name__}: {str(e)[:120]}) -> LightGBM on CPU")
            BACKEND["name"] = "lgb"
    return _fit_lgb(X, y, w, feats, Xv, yv, wv, rounds, lr, mono)


def cv_oof(X, y, w, groups, feats, lr=0.05, mono=None, label=""):
    """Out-of-fold predictions over the distinct values of `groups`, then a final model on all rows."""
    oof = np.zeros(len(y), dtype=np.float32)
    iters = []
    for g in np.unique(groups):
        tr, va = groups != g, groups == g
        m = fit(X[tr], y[tr], w[tr], feats, X[va], y[va], w[va], lr=lr, mono=mono)
        oof[va] = m.predict(X[va])
        iters.append(m.n)
        say(f"  {label} fold {g}: rounds={m.n} valid_rows={va.sum():,}")
    rounds = int(np.mean(iters) * 1.1) + 1
    final = fit(X, y, w, feats, rounds=rounds, lr=lr, mono=mono)
    return oof, final


# ---------------------------------------------------------------- metric and decisions
def gold_counts():
    return pl.read_parquet(io.gt_pairs_path()).group_by("s1_id").len("ng")


def f05(sel, s1_ids, gold_n):
    """Macro F0.5 over s1_ids. sel: predicted pairs with label and w. Returns (test-like, plain):
    test-like counts each predicted non-match with its decoy weight w."""
    base = pl.DataFrame({"s1_id": s1_ids}).join(gold_n, on="s1_id", how="left").fill_null(0)
    agg = sel.group_by("s1_id").agg((pl.col("label") == 1).sum().alias("tp"),
                                    pl.when(pl.col("label") != 1).then(pl.col("w")).otherwise(0.0).sum().alias("fpw"),
                                    (pl.col("label") != 1).sum().alias("fp"))
    t = base.join(agg, on="s1_id", how="left").fill_null(0)

    def sc(fp):
        return (pl.when((pl.col("tp") == 0) & (pl.col(fp) == 0) & (pl.col("ng") == 0)).then(1.0)
                .when(pl.col("tp") == 0).then(0.0)
                .otherwise(1.25 * pl.col("tp") / (1.25 * pl.col("tp") + pl.col(fp) + 0.25 * (pl.col("ng") - pl.col("tp")))))
    r = t.select(sc("fpw").mean().alias("w"), sc("fp").mean().alias("u"))
    return float(r["w"][0]), float(r["u"][0])


def select(df, cfg, p_empty=None, tau=None):
    """Matches (all columns kept) of a pairs frame with column p, by rule cfg; S1s whose
    no-match probability >= tau get none."""
    ex = decide.exclusive(df)
    if cfg["method"] == "thr":
        sel = decide.select_thr(ex, cfg["t1"], cfg["t2"])
    else:
        sel = ex.join(decide.select_bestk(ex.select("s1_id", "cand_id", "p"), cfg["floor"]),
                      on=["s1_id", "cand_id"], how="semi")
    if tau is not None and p_empty is not None:
        sel = sel.join(p_empty.filter(pl.col("p_empty") >= tau).select("s1_id"), on="s1_id", how="anti")
    return sel


def tune(df, s1_ids, gold_n, p_empty=None, taus=(None,)):
    """Best (rule, tau) on the test-like estimate. df: pairs with p, label, w."""
    res = []
    for cfg in RULES:
        base = select(df, cfg)
        for tau in taus:
            sel = base if tau is None else base.join(
                p_empty.filter(pl.col("p_empty") >= tau).select("s1_id"), on="s1_id", how="anti")
            res.append((*f05(sel, s1_ids, gold_n), cfg, tau))
    res.sort(key=lambda r: (-r[0], -r[1]))
    seen = set()
    for w_, u_, cfg, tau in res:          # best tau per rule: 8 distinct rules, not tau variants of one
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        say(f"    test-like {w_:.5f}  plain {u_:.5f}  {cfg}  no-match tau={tau}")
        if len(seen) == 8:
            break
    return res[0][2], res[0][3]


# ---------------------------------------------------------------- outputs
def write_variant(name, matches):
    out = C.OUT.parent / f"output_{name}"
    out.mkdir(parents=True, exist_ok=True)
    all_s1 = pl.read_parquet(io.raw_path("test", "s1"), columns=["entity_id"])["entity_id"].to_list()
    io.write_id_lists(all_s1, matches.select("s1_id", "cand_id"), "cand_id", out / "matching_results.tsv",
                      "matched_entity_ids")
    cand = STACK / "candidate_pairs.tsv"
    if not cand.exists():
        pairs = pl.concat([pl.read_parquet(io.cand_path("all", "test", c), columns=["s1_id", "cand_id"])
                           for c in io.countries("test")])
        io.write_id_lists(all_s1, pairs, "cand_id", cand, "candidate_entity_ids")
    shutil.copy(cand, out / "candidate_pairs.tsv")
    say(f"  wrote {out}: {matches.height:,} matches")
    io.check_outputs(out)


# ---------------------------------------------------------------- stage 1
def _quick_p(X, y, fold, feats):
    """p for the decoy weights: 2 models on alternating dev folds, each predicting the other half."""
    p = np.zeros(len(y), dtype=np.float32)
    half = np.where(fold < 0, -1, fold % 2)
    for g in (0, 1):
        tr, va = half == 1 - g, half == g
        m = fit(X[tr], y[tr], np.ones(tr.sum(), dtype=np.float32), feats, rounds=300, lr=0.1)
        p[va] = m.predict(X[va])
        p[half == -1] += m.predict(X[half == -1]) / 2
    return np.clip(p, 0.01, 0.99)


def stage1():
    t0 = time.time()
    REPORT.unlink(missing_ok=True)
    df = load_train()
    feats = feature_names(df)
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(np.float32)
    fold = df["fold"].to_numpy()
    dev, lock = fold >= 0, fold == -1
    mono = [1 if f in MONOTONE_UP else 0 for f in feats]
    say(f"stage 1: {len(y):,} train pairs, {len(feats)} features")
    if shift.available():
        d = np.concatenate([shift.ratio(b) for b in df.iter_slices(2_000_000)])
    else:
        say("  WARNING: no decoy model (shift stage failed) -> unweighted")
        d = np.ones(len(y), dtype=np.float32)
    pq_ = _quick_p(X, y, fold, feats)
    w = np.where(y == 1, 1.0, np.clip(d + (d - 1) * pq_ / (1 - pq_), 1.0, 50.0)).astype(np.float32)
    say(f"  decoy weights: non-matches mean {w[y == 0].mean():.2f}, share > 2: {(w[y == 0] > 2).mean():.3f}")
    oof, final = cv_oof(X[dev], y[dev], w[dev], fold[dev], feats, mono=mono, label="stage 1")
    raw = np.zeros(len(y), dtype=np.float32)
    raw[dev] = oof
    raw[lock] = final.predict(X[lock])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw[dev], y[dev], sample_weight=w[dev])
    p1 = iso.predict(raw).astype(np.float32)
    keep = df.select("s1_id", "cand_id", "country", "fold", "label")
    tr = keep.with_columns(pl.Series("w", w), pl.Series("p1", p1))
    STACK.mkdir(parents=True, exist_ok=True)
    tr.write_parquet(STACK / "p1_train.parquet")
    # old model (first submissions) on the lockbox, to calibrate the test-like estimate: LB 0.893
    from . import model as oldm
    lock_df = df.filter(pl.col("fold") == -1)
    p_old = oldm.predict(lock_df, C.WORK / "model")
    del df, X
    gold_n = gold_counts()
    s1_lock = io.load_sample().filter((pl.col("role") == "s1") & (pl.col("fold") == -1))["entity_id"].to_list()
    s1_dev = io.load_sample().filter((pl.col("role") == "s1") & (pl.col("fold") >= 0))["entity_id"].to_list()
    lk = tr.filter(pl.col("fold") == -1)
    rule0 = {"method": "thr", "t1": 0.6, "t2": 0.7}
    old = lk.with_columns(pl.Series("p", p_old))
    say("  test-like estimate calibration (leaderboard: first submission 0.893, v2 0.941):")
    say("    old model, rule 0.6/0.7 on lockbox: test-like %.5f  plain %.5f" % f05(select(old, rule0), s1_lock, gold_n))
    say("    stage 1,   rule 0.6/0.7 on lockbox: test-like %.5f  plain %.5f"
        % f05(select(lk.rename({"p1": "p"}), rule0), s1_lock, gold_n))
    say("  stage 1 rule tuning on out-of-fold (dev):")
    cfg, _ = tune(tr.filter(pl.col("fold") >= 0).rename({"p1": "p"}), s1_dev, gold_n)
    say("  stage 1 LOCKBOX with %s: test-like %.5f  plain %.5f" % ((cfg,) + f05(select(lk.rename({"p1": "p"}), cfg), s1_lock, gold_n)))
    json.dump(cfg, open(STACK / "rule_s1.json", "w"))
    # test
    parts = []
    for c in io.countries("test"):
        for batch in pq.ParquetFile(io.feat_path("test", c)).iter_batches(batch_size=2_000_000):
            f = pl.from_arrow(batch)
            p = iso.predict(final.predict(f.select(feats).to_numpy().astype(np.float32))).astype(np.float32)
            parts.append(f.select("s1_id", "cand_id").with_columns(pl.lit(c).alias("country"), pl.Series("p1", p)))
    te = pl.concat(parts)
    te.write_parquet(STACK / "p1_test.parquet")
    write_variant("s1", select(te.rename({"p1": "p"}), cfg))
    say(f"stage 1 done in {(time.time() - t0) / 60:.1f} min ({BACKEND['name']})")


# ---------------------------------------------------------------- stage 2
def sibling_features(df):
    """One round of message passing between the candidates of an S1 (the graph step that gave the Foursquare
    matching winners +0.039). A decoy is a near-copy of a business with its house number shifted UP by a k in
    DECOY_K, so a candidate with the same core name as a strong sibling (p1 >= 0.5) at a number k lower is the
    decoy, and that sibling the original. Unlike first_sdiff it works when the S1's own number is missing or
    garbled. Only candidates with p1 >= 0.02 are compared (the rest are never matched); same rule on train and test."""
    strong = df.filter(pl.col("p1") >= 0.5).select("s1_id", "cn", pl.col("cfn").alias("sfn"), pl.col("cand_id").alias("sid"))
    j = (df.filter(pl.col("p1") >= 0.02).select("s1_id", "cand_id", "cn", "cfn")
         .join(strong, on=["s1_id", "cn"]).filter(pl.col("sid") != pl.col("cand_id")))
    d = pl.col("cfn") - pl.col("sfn")
    ks = [float(k) for k in DECOY_K]
    agg = j.group_by("s1_id", "cand_id").agg(d.is_in(ks).any().cast(pl.Int8).alias(SIB[0]),
                                             (-d).is_in(ks).any().cast(pl.Int8).alias(SIB[1]),
                                             (d == 0).sum().cast(pl.Int16).alias(SIB[2]))
    return df.join(agg, on=["s1_id", "cand_id"], how="left", maintain_order="left").with_columns(
        [pl.col(c).fill_null(0) for c in SIB])


def group_features(df, has_ce):
    strong = (pl.col("p1") >= 0.5).cast(pl.Int32)
    ex = [pl.col("p1").max().over("s1_id").alias("g_p1_max"),
          pl.col("p1").sum().over("s1_id").alias("g_p1_sum"),
          pl.col("p1").rank("ordinal", descending=True).over("s1_id").cast(pl.Int32).alias("g_p1_rank"),
          pl.col("p1").rank("ordinal", descending=True).over(["s1_id", "src"]).cast(pl.Int32).alias("g_p1_rank_src"),
          strong.sum().over("s1_id").alias("g_n_strong"),
          pl.col("p1").max().over("cand_id").alias("g_p1_max_cand"),
          pl.when(pl.col("cf") == 0).then(None).otherwise(strong.sum().over(["s1_id", "cf"]) - strong)
          .alias("g_strong_same_first"),
          (strong.sum().over(["s1_id", "cn"]) - strong).alias("g_strong_same_name")]
    if has_ce:
        ex += [pl.col("ce").max().over("s1_id").alias("g_ce_max"),
               pl.col("ce").rank("ordinal", descending=True).over("s1_id").cast(pl.Int32).alias("g_ce_rank")]
    df = df.with_columns(ex)
    others = (pl.col("g_n_strong") - strong).clip(lower_bound=1)
    post = [(pl.col("g_p1_max") - pl.col("p1")).alias("g_p1_gap"),
            (pl.col("g_p1_max_cand") - pl.col("p1")).alias("g_p1_gap_cand"),
            (pl.col("g_strong_same_first") / others).alias("g_frac_same_first"),
            (pl.col("g_strong_same_name") / others).alias("g_frac_same_name")]
    if has_ce:
        post.append((pl.col("g_ce_max") - pl.col("ce")).alias("g_ce_gap"))
    return sibling_features(df.with_columns(post))


def s2_feats(has_ce):
    g = ["g_p1_max", "g_p1_sum", "g_p1_rank", "g_p1_rank_src", "g_n_strong", "g_p1_max_cand", "g_strong_same_first",
         "g_strong_same_name", "g_p1_gap", "g_p1_gap_cand", "g_frac_same_first", "g_frac_same_name"] + SIB
    if has_ce:
        g += ["ce", "g_ce_max", "g_ce_rank", "g_ce_gap"]
    return ["p1"] + S2_BASE + g


def s2_frame(split, c, p1, ce):
    """Stage-2 rows for one country: keys, base features, p1 (+ label/fold/w on train), ce, group features."""
    f = pl.read_parquet(io.feat_path(split, c), columns=KEYS + S2_BASE)
    f = f.join(p1, on=["s1_id", "cand_id"], how="inner")
    if ce is not None:
        f = f.join(ce, on=["s1_id", "cand_id"], how="left")
    f = group_features(f, ce is not None)
    return f.with_columns(pl.lit(c).alias("country"))


def predict_sliced(m, iso, df, feats, n=2_000_000):
    """Calibrated predictions without building one huge matrix (India test has ~30M pairs)."""
    return np.concatenate([iso.predict(m.predict(s.select(feats).to_numpy().astype(np.float32)))
                           for s in df.iter_slices(n)]).astype(np.float32)


def s1_summary(df, pcol):
    """Per-S1 aggregates for the no-match model."""
    return df.group_by("s1_id").agg(
        pl.col(pcol).max().alias("a_max"), pl.col(pcol).sum().alias("a_sum"),
        (pl.col(pcol) >= 0.5).sum().alias("a_n50"), (pl.col(pcol) >= 0.2).sum().alias("a_n20"),
        pl.len().alias("a_n"), pl.col("p1").max().alias("a_p1max"),
        pl.col("g_strong_same_first").max().alias("a_same_first"),
        pl.col(pcol).sort(descending=True).slice(1, 1).first().alias("a_second"))


A_FEATS = ["a_max", "a_sum", "a_n50", "a_n20", "a_n", "a_p1max", "a_same_first", "a_second"]


def stage2(selftrain=True):
    t0 = time.time()
    ce_tr = STACK / "ce_train.parquet"
    has_ce = ce_tr.exists() and (STACK / "ce_test.parquet").exists()
    say(f"stage 2: cross-encoder score {'available' if has_ce else 'NOT available (stage 2 without it)'}")
    p1_tr = pl.read_parquet(STACK / "p1_train.parquet")
    ce_train = pl.read_parquet(ce_tr).drop("country") if has_ce else None
    tr = pl.concat([s2_frame("train", c, p1_tr.filter(pl.col("country") == c).drop("country"), ce_train)
                    for c in io.countries("train")], how="diagonal_relaxed")
    tr = tr.filter(pl.col("fold").is_in([2, 3, 4, -1]))
    feats = s2_feats(has_ce)
    dev = tr.filter(pl.col("fold") >= 2)
    X = dev.select(feats).to_numpy().astype(np.float32)
    y = dev["label"].to_numpy().astype(np.float32)
    w = dev["w"].to_numpy().astype(np.float32)
    say(f"  {dev.height:,} training pairs (folds 2-4), {len(feats)} features")
    oof, final = cv_oof(X, y, w, dev["fold"].to_numpy(), feats, label="stage 2")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y, sample_weight=w)
    dev = dev.with_columns(pl.Series("p", iso.predict(oof).astype(np.float32)))
    lk = tr.filter(pl.col("fold") == -1)
    lk = lk.with_columns(pl.Series("p", predict_sliced(final, iso, lk, feats)))
    # no-match model on S1 aggregates of stage-2 p
    gold_n = gold_counts()
    sample = io.load_sample().filter(pl.col("role") == "s1").select(pl.col("entity_id").alias("s1_id"), "fold", "country_key")
    s1_dev = sample.filter(pl.col("fold").is_in([2, 3, 4]))
    s1_lock = sample.filter(pl.col("fold") == -1)
    agg = s1_summary(dev, "p").join(s1_dev, on="s1_id").join(gold_n, on="s1_id", how="left").fill_null(0)
    Xa = agg.select(A_FEATS).to_numpy().astype(np.float32)
    ya = (agg["ng"].to_numpy() == 0).astype(np.float32)
    oof_a, fin_a = cv_oof(Xa, ya, np.ones(len(ya), dtype=np.float32), agg["fold"].to_numpy(), A_FEATS, label="no-match")
    pe_dev = agg.select("s1_id").with_columns(pl.Series("p_empty", oof_a))
    agg_l = s1_summary(lk, "p")
    pe_lock = agg_l.select("s1_id").with_columns(pl.Series("p_empty", fin_a.predict(agg_l.select(A_FEATS).to_numpy().astype(np.float32))))
    say(f"  no-match model: S1s without matches in folds 2-4 {ya.mean():.3f}; mean predicted {oof_a.mean():.3f}")
    say("  stage 2 rule + no-match tuning on out-of-fold (folds 2-4):")
    cfg, tau = tune(dev, s1_dev["s1_id"].to_list(), gold_n, pe_dev, TAUS)
    sel = select(lk, cfg, pe_lock, tau)
    say("  stage 2 LOCKBOX with %s tau=%s: test-like %.5f  plain %.5f" % ((cfg, tau) + f05(sel, s1_lock["s1_id"].to_list(), gold_n)))
    for c in sorted(s1_lock["country_key"].unique().to_list()):
        ids = s1_lock.filter(pl.col("country_key") == c)["s1_id"].to_list()
        say("    %s: test-like %.5f  plain %.5f" % ((c,) + f05(sel.filter(pl.col("s1_id").is_in(ids)), ids, gold_n)))
    json.dump({"rule": cfg, "tau": tau, "features": feats}, open(STACK / "rule_s2.json", "w"))
    # stage-2 probabilities kept for a later ensemble (with the rerank model): lockbox + dev out-of-fold
    lk.select("s1_id", "cand_id", "country", "fold", "label", "w", "p").write_parquet(STACK / "p2_lock.parquet")
    dev.select("s1_id", "cand_id", "country", "fold", "label", "w", "p").write_parquet(STACK / "p2_dev.parquet")
    del tr, X
    # test
    p1_te = pl.read_parquet(STACK / "p1_test.parquet")
    ce_te = pl.read_parquet(STACK / "ce_test.parquet").drop("country") if has_ce else None
    outs, fr, kept = [], None, []
    for c in io.countries("test"):
        f = s2_frame("test", c, p1_te.filter(pl.col("country") == c).drop("country"), ce_te)
        f = f.with_columns(pl.Series("p", predict_sliced(final, iso, f, feats)))
        kept.append(f.filter(pl.col("p") >= 0.01).select("s1_id", "cand_id", "country", "p"))
        a = s1_summary(f, "p")
        pe = a.select("s1_id").with_columns(pl.Series("p_empty", fin_a.predict(a.select(A_FEATS).to_numpy().astype(np.float32))))
        m = select(f.select("s1_id", "cand_id", "p"), cfg, pe, tau)
        outs.append(m.select("s1_id", "cand_id"))
        say(f"  test {c}: {f.height:,} pairs -> {m.height:,} matches, S1 with none {1 - m['s1_id'].n_unique() / a.height:.4f}")
        if c == "france" and selftrain:
            fr = f
        del f
    pl.concat(kept).write_parquet(STACK / "p2_test.parquet")
    del kept
    write_variant("s2", pl.concat(outs))
    if fr is not None:
        _selftrain_france(fr, dev, feats, final, iso, fin_a, cfg, tau, outs)
    say(f"stage 2 done in {(time.time() - t0) / 60:.1f} min")


def _selftrain_france(fr, dev, feats, final, iso, fin_a, cfg, tau, outs):
    """France never appears in train: refit stage 2 with confident France predictions added
    (matches p >= 0.97 kept by the rule; non-matches p <= 0.05 ranked in the S1's top 10)."""
    t0 = time.time()
    chosen = select(fr.select("s1_id", "cand_id", "p"), cfg)
    pos = fr.join(chosen.filter(pl.col("p") >= 0.97).select("s1_id", "cand_id"), on=["s1_id", "cand_id"], how="semi")
    neg = fr.filter((pl.col("p") <= 0.05) & (pl.col("g_p1_rank") <= 10)).join(pos.select("s1_id").unique(), on="s1_id", how="semi")
    n = min(pos.height, neg.height, 300_000)
    if n < 1000:
        say(f"  France self-training skipped: too few confident pairs ({pos.height}, {neg.height})")
        return
    pos, neg = pos.sample(n, seed=1), neg.sample(n, seed=1)
    Xp = np.vstack([pos.select(feats).to_numpy(), neg.select(feats).to_numpy()]).astype(np.float32)
    yp = np.r_[np.ones(n), np.zeros(n)].astype(np.float32)
    X = np.vstack([dev.select(feats).to_numpy().astype(np.float32), Xp])
    y = np.r_[dev["label"].to_numpy().astype(np.float32), yp]
    w = np.r_[dev["w"].to_numpy().astype(np.float32), np.full(2 * n, 0.5, dtype=np.float32)]
    m2 = fit(X, y, w, feats, rounds=final.n)
    f = fr.with_columns(pl.Series("p", predict_sliced(m2, iso, fr, feats)))
    a = s1_summary(f, "p")
    pe = a.select("s1_id").with_columns(pl.Series("p_empty", fin_a.predict(a.select(A_FEATS).to_numpy().astype(np.float32))))
    m = select(f.select("s1_id", "cand_id", "p"), cfg, pe, tau)
    before = select(fr.select("s1_id", "cand_id", "p"), cfg).height
    say(f"  France self-training: {n:,} + {n:,} pseudo-labels; France matches {before:,} -> {m.height:,} "
        f"({(time.time() - t0) / 60:.1f} min)")
    fr_ids = set(fr["s1_id"].unique().to_list())
    rest = [o.filter(~pl.col("s1_id").is_in(list(fr_ids))) for o in outs]
    write_variant("s2fr", pl.concat(rest + [m.select("s1_id", "cand_id")]))
