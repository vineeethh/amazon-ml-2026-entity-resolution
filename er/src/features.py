"""Pair features for every (S1, candidate) pair. Also writes the candidate union
(cand/all_*), which is exactly what the model scores -> candidate_pairs.tsv."""
import shutil
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from . import config as C
from . import embed
from . import io_utils as io

VIEWS = ["name_norm", "name_core", "name_ns", "name_dba", "name_key", "legal", "is_domain",
         "is_native", "is_dba", "addr_norm", "addr_core", "addr_nums", "addr_first", "addr_empty"]
ID_COLS = ["s1_id", "cand_id", "src", "country", "fold", "label"]


def candidate_union(split, country):
    blk = pl.read_parquet(io.cand_path("blk", split, country))
    ep = io.cand_path("emb", split, country)
    cand = blk
    if ep.exists():
        emb = pl.read_parquet(ep).drop("emb_cos")
        cand = blk.join(emb, on=["s1_id", "cand_id", "src", "qi", "pi"], how="full", coalesce=True)
        cand = cand.with_columns(pl.col("blk_score").fill_null(0.0), pl.col("blk_n").fill_null(0),
                                 pl.col("blk_rank").fill_null(99), pl.col("blk_rrank").fill_null(99))
    cand.write_parquet(io.cand_path("all", split, country))
    return cand


def _cp(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32)


def string_features(A, B):
    """A, B: polars frames of aligned views (S1 side, candidate side).
    Similarities are NaN where either side is empty: missing is not the same as different."""
    f, cache = {}, {}

    def col(side, df, c):
        if (side, c) not in cache:
            s = df[c]
            cache[(side, c)] = (s.to_list(), (s.str.len_chars() == 0).to_numpy())
        return cache[(side, c)]

    def sim(name, ca, cb, scorer):
        a, ea = col("A", A, ca)
        b, eb = col("B", B, cb)
        x = _cp(a, b, scorer)
        x[ea | eb] = np.nan
        f[name] = x

    sim("nm_ratio", "name_core", "name_core", fuzz.ratio)
    sim("nm_tset", "name_core", "name_core", fuzz.token_set_ratio)
    sim("nm_tsort", "name_core", "name_core", fuzz.token_sort_ratio)
    sim("nm_partial", "name_core", "name_core", fuzz.partial_ratio)
    sim("nn_tset", "name_norm", "name_norm", fuzz.token_set_ratio)
    sim("ns_jw", "name_ns", "name_ns", JaroWinkler.normalized_similarity)
    sim("ns_partial", "name_ns", "name_ns", fuzz.partial_ratio)
    sim("key_tset", "name_key", "name_key", fuzz.token_set_ratio)
    sim("dba1", "name_core", "name_dba", fuzz.token_set_ratio)
    sim("dba2", "name_dba", "name_core", fuzz.token_set_ratio)
    f["dba_tset"] = np.fmax(f.pop("dba1"), f.pop("dba2"))
    sim("ad_tset", "addr_core", "addr_core", fuzz.token_set_ratio)
    sim("ad_tsort", "addr_core", "addr_core", fuzz.token_sort_ratio)
    sim("an_ratio", "addr_norm", "addr_norm", fuzz.ratio)
    sim("num_tset", "addr_nums", "addr_nums", fuzz.token_set_ratio)
    return f


def pair_frame(split, country, cand):
    """Row-wise pair features, yielded one slice of `cand` at a time (in cand order).
    Every feature here depends on its own row only, so the slice size never changes a value."""
    s1 = pl.read_parquet(io.norm_path(split, "s1", country), columns=["entity_id", "fold"] + VIEWS)
    pool = pl.read_parquet(io.norm_path(split, "pool", country), columns=VIEWS)
    freq = pl.read_parquet(C.WORK / "norm" / f"{split}_name_freq.parquet").filter(
        pl.col("country_key") == country).drop("country_key")
    s1 = s1.join(freq, on="name_core", how="left", maintain_order="left")
    has_emb = io.emb_path(split, "s1", country).exists()
    for ch in cand.iter_slices(n_rows=C.FEAT_CHUNK):
        qi, pi = ch["qi"].to_numpy(), ch["pi"].to_numpy()
        A, B = s1[qi], pool[pi]
        f = string_features(A, B)
        # numbers: exact Jaccard of number sets
        la = A["addr_nums"].str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
        lb = B["addr_nums"].str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
        inter = la.list.set_intersection(lb).list.len()
        union = la.list.set_union(lb).list.len()
        f["num_jacc"] = (inter / union).cast(pl.Float32).to_numpy()   # NaN when both empty
        fa, fb = A["addr_first"].to_numpy(), B["addr_first"].to_numpy()
        f["first_eq"] = np.where((fa == "") | (fb == ""), -1, (fa == fb).astype(np.int8)).astype(np.int8)
        la_, lb_ = A["legal"].to_numpy(), B["legal"].to_numpy()
        f["legal_eq"] = np.where((la_ == "") | (lb_ == ""), -1, (la_ == lb_).astype(np.int8)).astype(np.int8)
        f["cand_domain"] = B["is_domain"].to_numpy().astype(np.int8)
        f["cand_native"] = B["is_native"].to_numpy().astype(np.int8)
        f["cand_dba"] = B["is_dba"].to_numpy().astype(np.int8)
        f["s1_addr_empty"] = A["addr_empty"].to_numpy().astype(np.int8)
        f["cand_addr_empty"] = B["addr_empty"].to_numpy().astype(np.int8)
        na = A["name_core"].str.count_matches(" ").to_numpy() + 1
        nb = B["name_core"].str.count_matches(" ").to_numpy() + 1
        f["ntok_s1"], f["ntok_cand"] = na.astype(np.int16), nb.astype(np.int16)
        f["name_freq"] = A["name_freq"].fill_null(1).to_numpy().astype(np.float32)
        f["fold"] = A["fold"].to_numpy()
        out = pl.concat([ch.select("s1_id", "cand_id", "src", "qi", "pi", "blk_score", "blk_n",
                                   "blk_rank", "blk_rrank"), pl.DataFrame(f)], how="horizontal")
        if has_emb:
            out = out.with_columns(pl.Series("emb_cos", embed.pair_cos(split, country, qi, pi)))
        else:
            out = out.with_columns(pl.lit(None, dtype=pl.Float32).alias("emb_cos"))
        yield out.with_columns(SIMPLE.alias("simple"))


SIMPLE = (pl.col("nm_tset").fill_null(0) + pl.col("ad_tset").fill_null(0)
          + pl.col("num_tset").fill_null(0) / 2 + pl.col("key_tset").fill_null(0) / 2)


def context_features(df):
    """How a pair compares with the other candidates of the same S1 and the same record.
    df needs only qi (one per S1), pi (one per pool record), src and simple; within a country
    qi/pi identify s1_id/cand_id one-to-one, so grouping on them is the same grouping."""
    return df.select(
        pl.col("simple").rank("ordinal", descending=True).over(["qi", "src"]).cast(pl.Int16).alias("rk_simple"),
        (pl.col("simple").max().over(["qi", "src"]) - pl.col("simple")).alias("gap_simple"),
        pl.col("simple").rank("ordinal", descending=True).over("pi").cast(pl.Int16).alias("rrk_simple"),
        (pl.col("simple").max().over("pi") - pl.col("simple")).alias("rgap_simple"),
        pl.len().over("qi").cast(pl.Int16).alias("n_cand_s1"),
        pl.len().over("pi").cast(pl.Int16).alias("n_s1_cand"),
        (pl.col("src") == "s3").cast(pl.Int8).alias("src_s3"),
    )


def build(split, country):
    """Two passes so RAM holds one slice of wide rows at a time (India test is ~25M pairs):
    1) row-wise features per slice -> temp parquet parts, keeping only (qi, pi, src, simple);
    2) context features on that narrow frame, attached back part by part, streamed to one file."""
    t0 = time.time()
    cand = candidate_union(split, country)
    tmp = C.WORK / "feat" / f"_tmp_{split}_{country}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    parts, narrow = [], []
    for i, part in enumerate(pair_frame(split, country, cand)):
        narrow.append(part.select("qi", "pi", "src", "simple"))
        parts.append(tmp / f"{i:05d}.parquet")
        part.write_parquet(parts[-1])
    del cand
    ctx = context_features(pl.concat(narrow))
    del narrow
    gt = (pl.read_parquet(io.gt_pairs_path()).with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
          if split == "train" else None)
    start = 0
    for p in parts:
        df = pl.read_parquet(p)
        df = pl.concat([df, ctx.slice(start, df.height)], how="horizontal").with_columns(
            pl.lit(country).alias("country"))
        start += df.height
        if gt is not None:
            df = df.join(gt, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("label").fill_null(0))
        else:
            df = df.with_columns(pl.lit(-1, dtype=pl.Int8).alias("label"))
        df.write_parquet(p)
    out = io.feat_path(split, country)
    pl.scan_parquet(parts).sink_parquet(out)
    shutil.rmtree(tmp)
    meta = pq.ParquetFile(out).metadata
    print(f"  features {split} {country}: {meta.num_rows:,} pairs, {meta.num_columns} cols "
          f"in {time.time() - t0:.0f}s")


def feature_names(df):
    skip = set(ID_COLS) | {"qi", "pi", "simple"}
    return [c for c in df.columns if c not in skip]
