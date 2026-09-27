"""Measure the test decoys directly (train has labels, test does not; the excess in test is the decoys).
A. house-number decoys: same (country, name_core, address with the first number masked) as an S1, other number
B. name decoys: same (country, full address incl. number) as an S1, name_core differs by one word"""
import os
from collections import Counter

import polars as pl
from rapidfuzz import fuzz

W = os.environ["ER_WORK"] + "/slim"
COLS = ["entity_id", "country_key", "name_core", "addr_norm", "addr_first"]
gt = pl.read_parquet(f"{W}/train_gt.parquet").with_columns(pl.lit(1).alias("label"))
s1_counts = {}


def scan(split, role):
    srcs = ["s1"] if role == "s1" else ["s2", "s3"]
    return pl.concat([pl.scan_parquet(f"{W}/{split}_{s}.parquet").select(COLS) for s in srcs]).filter(
        (pl.col("addr_first") != "") & (pl.col("name_core") != ""))


def labelled(split, j):
    if split == "train":
        return j.join(gt, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("label").fill_null(0))
    return j.with_columns(pl.lit(-1).alias("label"))


for split in ("train", "test"):
    s1_counts[split] = pl.scan_parquet(f"{W}/{split}_s1.parquet").group_by("country_key").len().collect()
print("S1 per country:", {s: dict(d.iter_rows()) for s, d in s1_counts.items()})

# ---------------------------------------------------------------- A. house number
print("\n=== A. same name + same address except the first number: k = pool number - S1 number ===")
MASK = pl.col("addr_norm").str.replace(r"\b\d+\b", "#")
KA = ["country_key", "name_core", "addr_mask"]
resA = {}
for split in ("train", "test"):
    s1u = (scan(split, "s1").with_columns(MASK.alias("addr_mask"))
           .group_by(KA).agg(pl.len().alias("n"), pl.col("entity_id").first().alias("s1_id"),
                             pl.col("addr_first").first().alias("n0"))
           .filter(pl.col("n") == 1).drop("n"))
    pool = scan(split, "pool").with_columns(MASK.alias("addr_mask")).rename({"entity_id": "cand_id"})
    j = pool.join(s1u, on=KA).select("country_key", "s1_id", "cand_id", "n0", pl.col("addr_first").alias("n")).collect(
        engine="streaming")
    j = labelled(split, j).with_columns((pl.col("n").cast(pl.Int64, strict=False) - pl.col("n0").cast(pl.Int64, strict=False)).alias("k"))
    j = j.with_columns(pl.when(pl.col("k") == 0).then(pl.lit("0"))
                       .when(pl.col("k").is_between(1, 25)).then(pl.lit("+1..25"))
                       .when(pl.col("k").is_between(-25, -1)).then(pl.lit("-25..-1"))
                       .when(pl.col("k") > 25).then(pl.lit(">+25"))
                       .when(pl.col("k") < -25).then(pl.lit("<-25")).otherwise(pl.lit("nan")).alias("kbin"))
    resA[split] = j
    n_s1 = s1_counts[split].select(pl.col("len").sum()).item()
    t = j.group_by("kbin", "label").len().sort("kbin", "label").with_columns(
        (pl.col("len") / n_s1 * 1000).round(2).alias("per_1000_S1"))
    print(f"\n[{split}] pairs by k-bin (label: 1 true match, 0 non-match, -1 unknown/test)")
    print(t)
tr, te = resA["train"], resA["test"]
pos = tr.filter(pl.col("kbin") == "+1..25")
print(f"\nVETO SAFETY (train): pairs with k in +1..25: {pos.height:,}; share that are TRUE matches: "
      f"{pos['label'].mean():.4f}")
neg = tr.filter(pl.col("kbin") == "-25..-1")
print(f"               k in -25..-1: {neg.height:,}; share TRUE: {neg['label'].mean() if neg.height else float('nan'):.4f}")
print("\ntest k distribution for k in 1..25 (count):")
print(dict(sorted(Counter(te.filter(pl.col("kbin") == "+1..25")["k"].to_list()).items())))
print("train (non-match) k distribution for k in 1..25:")
print(dict(sorted(Counter(tr.filter((pl.col("kbin") == "+1..25") & (pl.col("label") == 0))["k"].to_list()).items())))
# do decoys sit on S1s that also have an exact-number copy?
for split, j in resA.items():
    has0 = j.filter(pl.col("kbin") == "0").select("s1_id").unique().with_columns(pl.lit(True).alias("has_copy"))
    d = j.filter(pl.col("kbin") == "+1..25").join(has0, on="s1_id", how="left").with_columns(pl.col("has_copy").fill_null(False))
    print(f"[{split}] +1..25 pairs whose S1 also has a same-number copy in the pool: {d['has_copy'].mean():.3f}")
by_c = te.filter(pl.col("kbin") == "+1..25").group_by("country_key").len().join(
    s1_counts["test"], on="country_key", suffix="_s1").with_columns((pl.col("len") / pl.col("len_s1")).round(4).alias("per_S1"))
print("test +1..25 per S1 by country:\n", by_c.sort("country_key"))
by_c = tr.filter(pl.col("kbin") == "+1..25").group_by("country_key").len().join(
    s1_counts["train"], on="country_key", suffix="_s1").with_columns((pl.col("len") / pl.col("len_s1")).round(4).alias("per_S1"))
print("train +1..25 per S1 by country:\n", by_c.sort("country_key"))

# ---------------------------------------------------------------- B. name
print("\n=== B. same full address (incl. number) as an S1, name_core differs ===")
KB = ["country_key", "addr_norm"]
resB = {}
for split in ("train", "test"):
    s1u = (scan(split, "s1").group_by(KB).agg(pl.len().alias("n"), pl.col("entity_id").first().alias("s1_id"),
                                              pl.col("name_core").first().alias("nc1")).filter(pl.col("n") == 1).drop("n"))
    pool = scan(split, "pool").rename({"entity_id": "cand_id"})
    j = pool.join(s1u, on=KB).select("country_key", "s1_id", "cand_id", "nc1", pl.col("name_core").alias("nc2")).collect(
        engine="streaming")
    j = labelled(split, j)
    tok = lambda c: pl.col(c).str.split(" ").list.unique()
    j = j.with_columns(tok("nc2").list.set_difference(tok("nc1")).alias("add"),
                       tok("nc1").list.set_difference(tok("nc2")).alias("drop"))
    j = j.with_columns(pl.col("add").list.len().alias("na"), pl.col("drop").list.len().alias("nd"))
    j = j.with_columns(pl.when((pl.col("na") == 0) & (pl.col("nd") == 0)).then(pl.lit("same"))
                       .when((pl.col("na") == 1) & (pl.col("nd") == 0)).then(pl.lit("add1"))
                       .when((pl.col("na") == 1) & (pl.col("nd") == 1)).then(pl.lit("swap1"))
                       .when((pl.col("na") == 0) & (pl.col("nd") == 1)).then(pl.lit("drop1"))
                       .otherwise(pl.lit("other")).alias("ncat"))
    sw = j.filter(pl.col("ncat") == "swap1")
    r = [fuzz.ratio(a[0], d[0]) for a, d in zip(sw["add"].to_list(), sw["drop"].to_list())]
    j = j.join(sw.select("s1_id", "cand_id").with_columns(pl.Series("swap_ratio", r, dtype=pl.Float64)),
               on=["s1_id", "cand_id"], how="left")
    j = j.with_columns(pl.when(pl.col("ncat") == "swap1")
                       .then(pl.when(pl.col("swap_ratio") >= 75).then(pl.lit("swap1-typo")).otherwise(pl.lit("swap1-word")))
                       .otherwise(pl.col("ncat")).alias("ncat"))
    resB[split] = j
    n_s1 = s1_counts[split].select(pl.col("len").sum()).item()
    print(f"\n[{split}] same-address pairs by name change")
    print(j.group_by("ncat", "label").len().sort("ncat", "label").with_columns((pl.col("len") / n_s1 * 1000).round(2).alias("per_1000_S1")))
tr, te = resB["train"], resB["test"]
for cat in ("add1", "swap1-word"):
    x = tr.filter(pl.col("ncat") == cat)
    print(f"VETO SAFETY (train) {cat}: {x.height:,} pairs, share TRUE {x['label'].mean() if x.height else float('nan'):.4f}")
# the words decoys bring in: how common are they in S1 names?
s1tok = Counter()
for nc in pl.read_parquet(f"{W}/test_s1.parquet", columns=["name_core"])["name_core"].to_list():
    s1tok.update(set(nc.split()))
for split, j in resB.items():
    words = [a[0] for a in j.filter(pl.col("ncat").is_in(["add1", "swap1-word"]) & (pl.col("label") != 1))["add"].to_list()]
    top = Counter(words).most_common(25)
    freq = sorted(s1tok.get(w, 0) for w in words)
    med = freq[len(freq) // 2] if freq else 0
    print(f"[{split}] non-match add1/swap1-word added words: n={len(words):,}; median count of the word among test S1 names={med}; "
          f"top: {top}")
print("\ntypo swaps (for contrast), train true matches, sample:",
      tr.filter((pl.col("ncat") == "swap1-typo") & (pl.col("label") == 1)).select("add", "drop").head(8).rows())
