"""File I/O: TSV -> parquet, the shared training sample with folds, output writers."""
import csv

import numpy as np
import pandas as pd
import polars as pl

from . import config as C

SOURCES = {"s1": "source1", "s2": "source2", "s3": "source3"}


# ---------------------------------------------------------------- paths
def tsv_path(split, src):
    return C.DATA / split / f"{split}_{SOURCES[src]}.tsv"


def raw_path(split, src):
    return C.WORK / "raw" / f"{split}_{src}.parquet"


def gt_pairs_path():
    return C.WORK / "raw" / "train_gt_pairs.parquet"


def decoy_path():
    return C.WORK / "raw" / "train_decoys.parquet"


def norm_path(split, role, country):
    """role: 's1' (queries) or 'pool' (S2+S3)."""
    return C.WORK / "norm" / f"{split}_{role}_{country}.parquet"


def cand_path(kind, split, country):
    return C.WORK / "cand" / f"{kind}_{split}_{country}.parquet"


def feat_path(split, country):
    return C.WORK / "feat" / f"{split}_{country}.parquet"


def emb_path(split, role, country):
    return C.WORK / "emb" / f"{split}_{role}_{country}.npy"


def ensure_dirs():
    for sub in ["raw", "norm", "cand", "feat", "emb", "model", "sample"]:
        (C.WORK / sub).mkdir(parents=True, exist_ok=True)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    C.OUT.mkdir(parents=True, exist_ok=True)


def country_key(s):
    return s.strip().lower()


# ---------------------------------------------------------------- stage: prepare
def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                       quoting=csv.QUOTE_NONE, encoding="utf-8", encoding_errors="replace")


def convert_all():
    """TSV -> zstd parquet (once). Adds a normalized country key."""
    ensure_dirs()
    for split in ("train", "test"):
        for src in SOURCES:
            out = raw_path(split, src)
            if out.exists():
                print(f"  exists: {out}")
                continue
            df = read_tsv(tsv_path(split, src))
            df["country_key"] = df["country"].map(country_key)
            df.to_parquet(out, compression="zstd", index=False)
            print(f"  wrote {out} rows={len(df):,}")
    out = gt_pairs_path()
    if not out.exists():
        gt = read_tsv(C.DATA / "train" / "train_ground_truth.tsv")
        gt = pl.from_pandas(gt).with_columns(
            pl.col("matched_entity_ids").str.split(",").alias("cand_id"))
        pairs = (gt.explode("cand_id")
                 .with_columns(pl.col("cand_id").str.strip_chars())
                 .filter(pl.col("cand_id") != "")
                 .select(pl.col("source1_entity_id").alias("s1_id"), "cand_id"))
        pairs.write_parquet(out, compression="zstd")
        print(f"  wrote {out} pairs={pairs.height:,}")


def make_sample():
    """Cluster sample of train + folds + lockbox. Everyone must use this same file."""
    out = C.WORK / "sample" / "sample.parquet"
    if out.exists():
        print(f"  exists: {out}")
        return
    rng = np.random.default_rng(C.SEED)
    s1 = pl.read_parquet(raw_path("train", "s1"), columns=["entity_id", "country_key"])
    pairs = pl.read_parquet(gt_pairs_path())
    u = rng.random(s1.height)
    s1 = s1.with_columns(pl.Series("u", u))
    s1s = s1.filter(pl.col("u") < C.TRAIN_FRAC)
    # folds: lockbox gets fold = -1
    v = rng.random(s1s.height)
    fold = np.where(v < C.LOCKBOX_FRAC, -1, rng.integers(0, C.N_FOLDS, s1s.height))
    s1s = s1s.with_columns(pl.Series("fold", fold.astype(np.int8))).select(
        pl.col("entity_id"), "country_key", "fold", pl.lit("s1").alias("role"))
    matched_all = pairs.select("cand_id").unique()
    keep_matched = pairs.join(s1s.select(pl.col("entity_id").alias("s1_id")), on="s1_id")
    pool_parts = []
    for src in ("s2", "s3"):
        p = pl.read_parquet(raw_path("train", src), columns=["entity_id", "country_key"])
        unmatched = p.join(matched_all.rename({"cand_id": "entity_id"}), on="entity_id", how="anti")
        w = rng.random(unmatched.height)
        pool_parts.append(unmatched.filter(pl.Series(w < C.TRAIN_FRAC)))
        pool_parts.append(p.join(keep_matched.select(pl.col("cand_id").alias("entity_id")),
                                 on="entity_id", how="semi"))
    pool = pl.concat(pool_parts).unique("entity_id").with_columns(
        pl.lit(-2).cast(pl.Int8).alias("fold"), pl.lit("pool").alias("role"))
    sample = pl.concat([s1s, pool.select(s1s.columns)])
    sample.write_parquet(out)
    print(f"  sample: S1={s1s.height:,} (lockbox={(fold == -1).sum():,}) pool={pool.height:,}")


def load_sample():
    return pl.read_parquet(C.WORK / "sample" / "sample.parquet")


def countries(split):
    s1 = pl.read_parquet(raw_path(split, "s1"), columns=["country_key"])
    return sorted(s1["country_key"].unique().to_list())


# ---------------------------------------------------------------- outputs
def write_id_lists(all_s1, pairs, id_col, path, header):
    """One row per S1 (empty list allowed). pairs: polars df with s1_id and id_col."""
    lists = pairs.group_by("s1_id").agg(pl.col(id_col).unique().sort().str.join(","))
    full = (pl.DataFrame({"s1_id": all_s1}).join(lists, on="s1_id", how="left")
            .with_columns(pl.col(id_col).fill_null("")))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(f"source1_entity_id\t{header}\n")
        for a, b in full.iter_rows():
            f.write(f"{a}\t{b}\n")
    return full


def check_outputs(out):
    """Same rules as the organizers' validator (run theirs too)."""
    t1 = pl.read_parquet(raw_path("test", "s1"), columns=["entity_id", "country_key"])
    pool_ids = set(pl.concat([pl.read_parquet(raw_path("test", s), columns=["entity_id"])
                              for s in ("s2", "s3")])["entity_id"].to_list())
    rd = lambda p: pl.read_csv(p, separator="\t", infer_schema=False, quote_char=None).fill_null("")
    m, cnd = rd(out / "matching_results.tsv"), rd(out / "candidate_pairs.tsv")
    errs = []
    for name, df, col in [("matching", m, "matched_entity_ids"), ("candidates", cnd, "candidate_entity_ids")]:
        if df.height != t1.height or df["source1_entity_id"].n_unique() != df.height:
            errs.append(f"{name}: row count / duplicate S1 problem")
        if set(df["source1_entity_id"].to_list()) != set(t1["entity_id"].to_list()):
            errs.append(f"{name}: S1 ids differ from test_source1")
        for lst in df[col].to_list():
            ids = [x for x in lst.split(",") if x]
            if len(ids) != len(set(ids)) or any(not (x.startswith("S2-") or x.startswith("S3-")) for x in ids) \
                    or any(x not in pool_ids for x in ids):
                errs.append(f"{name}: bad id list {lst[:80]}")
                break
    cm = dict(zip(cnd["source1_entity_id"].to_list(), cnd["candidate_entity_ids"].to_list()))
    for s, lst in zip(m["source1_entity_id"].to_list(), m["matched_entity_ids"].to_list()):
        if lst and not set(lst.split(",")) <= set(cm.get(s, "").split(",")):
            errs.append(f"matched ids not in candidates for {s}")
            break
    n = m.with_columns(pl.col("matched_entity_ids").str.split(",").list.eval(
        pl.element().filter(pl.element() != "")).list.len().alias("k")).join(
        t1.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id")
    print("  predicted matches per S1 by country:")
    print(n.group_by("country_key").agg(pl.col("k").mean().round(2).alias("mean_k"),
                                        (pl.col("k") == 0).mean().round(4).alias("share_empty")).sort("country_key"))
    print("  CHECKS:", "PASS" if not errs else "FAIL -> " + "; ".join(errs))
