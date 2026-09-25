"""Turn calibrated pair probabilities into match lists, and score them.

1. exclusivity: each S2/S3 record keeps only its best S1 (confirmed: 0 violations in train)
2. per S1, pick matches with either
   - 'thr': first match needs p >= t1, each extra needs p >= t2 (break-even ~0.5 / ~0.73-0.8)
   - 'bestk': prune p < floor, then choose k maximizing expected F0.5 (exact DP)
Both are tuned on out-of-fold predictions; the lockbox gives the honest score.
"""
import functools
import itertools
import json

import numpy as np
import polars as pl

from . import config as C


def exclusive(df):
    """Keep each candidate record only with its highest-probability S1."""
    return df.sort("p", descending=True).unique("cand_id", keep="first", maintain_order=True)


def select_thr(df, t1, t2):
    df = df.with_columns(
        pl.col("p").rank("ordinal", descending=True).over("s1_id").alias("_r"),
        pl.col("p").max().over("s1_id").alias("_top"))
    keep = ((pl.col("_r") == 1) & (pl.col("p") >= t1)) | \
           ((pl.col("_r") > 1) & (pl.col("p") >= t2) & (pl.col("_top") >= t1))
    return df.filter(keep).drop("_r", "_top")


def _pb(ps):
    return functools.reduce(lambda d, q: np.convolve(d, [1 - q, q]), ps, np.array([1.0]))


def best_k(p):
    """p sorted descending. Returns k maximizing expected F0.5 (independence assumption)."""
    sc = [_pb(p)[0]]
    for k in range(1, len(p) + 1):
        A, B = _pb(p[:k]), _pb(p[k:])
        t, u = np.arange(len(A))[:, None], np.arange(len(B))[None, :]
        sc.append((np.outer(A, B) * np.where(t > 0, 1.25 * t / (k + 0.25 * (t + u)), 0)).sum())
    return int(np.argmax(sc))


def select_bestk(df, floor):
    d = df.filter(pl.col("p") >= floor).sort(["s1_id", "p"], descending=[False, True])
    grp = d.group_by("s1_id", maintain_order=True).agg("cand_id", "p")
    s1s, cands = [], []
    for s1, cs, ps in grp.iter_rows():
        k = best_k(np.asarray(ps[:12]))
        if k:
            s1s.extend([s1] * k)
            cands.extend(cs[:k])
    return pl.DataFrame({"s1_id": s1s, "cand_id": cands}, schema={"s1_id": pl.String, "cand_id": pl.String})


def apply(df, cfg):
    df = exclusive(df)
    if cfg["method"] == "thr":
        return select_thr(df, cfg["t1"], cfg["t2"]).select("s1_id", "cand_id")
    return select_bestk(df, cfg["floor"])


def macro_f05(pred, gold, s1_ids):
    """pred, gold: polars (s1_id, cand_id). s1_ids: every S1 being scored (singletons included)."""
    base = pl.DataFrame({"s1_id": s1_ids})
    tp = pred.join(gold, on=["s1_id", "cand_id"], how="semi").group_by("s1_id").len("tp")
    npred = pred.group_by("s1_id").len("np")
    ngold = gold.group_by("s1_id").len("ng")
    t = (base.join(tp, on="s1_id", how="left").join(npred, on="s1_id", how="left")
         .join(ngold, on="s1_id", how="left").fill_null(0))
    score = (pl.when((pl.col("np") == 0) & (pl.col("ng") == 0)).then(1.0)
             .when(pl.col("tp") == 0).then(0.0)
             .otherwise(1.25 * pl.col("tp") / (1.25 * pl.col("tp") + (pl.col("np") - pl.col("tp"))
                                                + 0.25 * (pl.col("ng") - pl.col("tp")))))
    return float(t.select(score.mean()).item())


def tune(pred_df, gold, s1_ids, verbose=True):
    """Grid-search both rules on OOF predictions. Returns best config and its score."""
    results = []
    for t1, t2 in itertools.product([0.3, 0.4, 0.5, 0.6], [0.5, 0.6, 0.7, 0.75, 0.8, 0.85]):
        cfg = {"method": "thr", "t1": t1, "t2": t2}
        results.append((macro_f05(apply(pred_df, cfg), gold, s1_ids), cfg))
    for floor in [0.05, 0.1, 0.2, 0.3]:
        cfg = {"method": "bestk", "floor": floor}
        results.append((macro_f05(apply(pred_df, cfg), gold, s1_ids), cfg))
    results.sort(key=lambda r: -r[0])
    if verbose:
        for s, cfg in results[:5]:
            print(f"    {s:.5f}  {cfg}")
    return results[0][1], results[0][0]


def save_cfg(cfg):
    (C.WORK / "model" / "decision.json").write_text(json.dumps(cfg))


def load_cfg():
    return json.loads((C.WORK / "model" / "decision.json").read_text())
