"""Pair features for every (S1, candidate) pair. Also writes the candidate union
(cand/all_*), which is exactly what the model scores -> candidate_pairs.tsv."""
import shutil
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from . import config as C
from . import embed
from . import io_utils as io

# House-number shifts of the data's decoys, measured on train (non-matches) and test alike: pool records with the
# S1's name and street and number + k have k in this set ~16-20k times each, any other k ~100-300 times.
# In train, same name + street with number +1..25 are 94% non-matches; with -25..-1, 99% matches (noise).
DECOY_K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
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


def number_relation(la, lb, fa, fb):
    """How the candidate's address numbers relate to the S1's. Noise adds or drops numbers or
    garbles a digit (7627 -> 07627, 8853 -> 853); the test decoys copy a business and shift its
    house number (2313 -> 2314, 3471 -> 3484), 4-8x more often than train has them.
    num_rel: 0 a side has no numbers, 1 same set, 2 candidate adds numbers, 3 candidate drops
    numbers, 4 both add and drop but the first number agrees, 5 same but the first number differs."""
    n1, n2 = la.list.len().to_numpy(), lb.list.len().to_numpy()
    only1 = la.list.set_difference(lb).list.len().to_numpy()
    only2 = lb.list.set_difference(la).list.len().to_numpy()
    rel = np.select([(n1 == 0) | (n2 == 0), (only1 == 0) & (only2 == 0), only1 == 0, only2 == 0, fa == fb],
                    [0, 1, 2, 3, 4], default=5).astype(np.int8)
    d = pl.DataFrame({"a": fa, "b": fb}, schema={"a": pl.String, "b": pl.String})
    a = d["a"].cast(pl.Int64, strict=False).cast(pl.Float64).to_numpy()   # '' or 19+ digits -> NaN
    b = d["b"].cast(pl.Int64, strict=False).cast(pl.Float64).to_numpy()
    diff = np.abs(a - b)
    empty = (fa == "") | (fb == "")
    lev = _cp(list(fa), list(fb), Levenshtein.distance)
    lev[empty] = np.nan
    affix = d.select(pl.col("a").str.starts_with(pl.col("b")) | pl.col("a").str.ends_with(pl.col("b"))
                     | pl.col("b").str.starts_with(pl.col("a")) | pl.col("b").str.ends_with(pl.col("a"))
                     ).to_series().to_numpy()
    kset = np.isin(b - a, DECOY_K)                         # NaN (no number) is never in the set
    return {"num_rel": rel,
            "first_kset": np.where(empty, -1, kset.astype(np.int8)).astype(np.int8),
            "first_sdiff": (b - a).astype(np.float32),     # decoys shift the number up: 2313 -> 2314
            "first_absdiff": diff.astype(np.float32),
            "first_reldiff": (diff / np.maximum(np.fmax(a, b), 1.0)).astype(np.float32),
            "first_lev": lev.astype(np.float32),
            "first_affix": np.where(empty, -1, affix.astype(np.int8)).astype(np.int8)}


def _max_lf(words, lf):
    """Per row, the highest word frequency (lf table) among the row's words; NaN for an empty list."""
    x = pl.DataFrame({"t": words}).with_row_index("r").explode("t").join(lf, on="t", how="left")
    x = x.with_columns(pl.when(pl.col("t").is_not_null()).then(pl.col("lf").fill_null(0.0)))
    return x.group_by("r").agg(pl.col("lf").max()).sort("r")["lf"].fill_null(np.nan).to_numpy().astype(np.float32)


def name_relation(na, nb, lf):
    """Core-name words the candidate adds / drops (decoys: 'Sam Trading' -> 'Sam Trading Exports',
    'SRI Services' -> 'SRI Spices'), how common those words are among S1 names (a decoy brings in a real,
    common word; a typo a rare one), and how alike an added and a dropped word are (typo: alike)."""
    tok = lambda s: s.str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    ta, tb = tok(na), tok(nb)
    add, drop = tb.list.set_difference(ta), ta.list.set_difference(tb)
    na_, nd_ = add.list.len().to_numpy(), drop.list.len().to_numpy()
    sim = _cp(add.list.first().fill_null("").to_list(), drop.list.first().fill_null("").to_list(), fuzz.ratio)
    sim[(na_ == 0) | (nd_ == 0)] = np.nan
    return {"nm_add": na_.astype(np.int16), "nm_drop": nd_.astype(np.int16),
            "nm_add_lf": _max_lf(add, lf), "nm_drop_lf": _max_lf(drop, lf), "nm_swap_sim": sim}


def pair_frame(split, country, cand):
    """Row-wise pair features, yielded one slice of `cand` at a time (in cand order).
    Every feature here depends on its own row only, so the slice size never changes a value."""
    s1 = pl.read_parquet(io.norm_path(split, "s1", country), columns=["entity_id", "fold"] + VIEWS)
    pool = pl.read_parquet(io.norm_path(split, "pool", country), columns=VIEWS)
    freq = pl.read_parquet(C.WORK / "norm" / f"{split}_name_freq.parquet").filter(
        pl.col("country_key") == country).drop("country_key")
    s1 = s1.join(freq, on="name_core", how="left", maintain_order="left")
    lf = pl.read_parquet(C.WORK / "norm" / f"{split}_tok_freq.parquet").filter(
        pl.col("country_key") == country).select("t", "lf")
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
        f.update(number_relation(la, lb, fa, fb))
        f.update(name_relation(A["name_core"], B["name_core"], lf))
        # candidate's first number as a key for context_features (0 = none); not a model feature
        f["cf"] = np.where(fb == "", 0, B["addr_first"].hash().to_numpy()).astype(np.uint64)
        # candidate's core name as a key for the group stage (stack.py); not a model feature
        f["cn"] = B["name_core"].hash().to_numpy().astype(np.uint64)
        # candidate's first number as a value (NaN = none) for the sibling features in stack.py; not a model feature
        f["cfn"] = B["addr_first"].cast(pl.Int64, strict=False).cast(pl.Float64).to_numpy()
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
    df needs only qi (one per S1), pi (one per pool record), src, simple, cf and first_eq; within
    a country qi/pi identify s1_id/cand_id one-to-one, so grouping on them is the same grouping.
    same_first_cnt / agree_first_cnt: a decoy's shifted house number is shared by few of the S1's
    other candidates, while the true copies mostly agree with the S1's own number."""
    return df.select(
        pl.when(pl.col("cf") == 0).then(None).otherwise(pl.len().over(["qi", "cf"]))
        .cast(pl.Int16).alias("same_first_cnt"),
        (pl.col("first_eq") == 1).cast(pl.Int16).sum().over("qi").cast(pl.Int16).alias("agree_first_cnt"),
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
        narrow.append(part.select("qi", "pi", "src", "simple", "cf", "first_eq"))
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
    skip = set(ID_COLS) | {"qi", "pi", "simple", "cf", "cn", "cfn"}
    return [c for c in df.columns if c not in skip]
