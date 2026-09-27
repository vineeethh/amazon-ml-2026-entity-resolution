"""House-number decoy veto: drop a predicted (S1, candidate) pair when the candidate has the S1's core name and
street and its house number is the S1's + k, k in DECOY_K (the data's decoy shifts).
Measured on train: same name + street with number +1..25 are 94% non-matches, and within DECOY_K ~98%.
(A name-word veto is NOT safe: one added / swapped word at the S1's address is 96-99.6% a true match in train.)
CLI: python veto.py <slim_dir> <split> <matches.tsv[.gz]> <out.tsv>
<slim_dir> holds {split}_s1/s2/s3.parquet from scripts/analysis_norm.py."""
import sys

import polars as pl

DECOY_K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
COLS = ["entity_id", "country_key", "name_core", "addr_norm", "addr_first"]
MASK = lambda c: pl.col(c).str.replace(r"\b\d+\b", "#")


def load(slim, split):
    s1 = pl.read_parquet(f"{slim}/{split}_s1.parquet", columns=COLS)
    pool = pl.concat([pl.read_parquet(f"{slim}/{split}_{s}.parquet", columns=COLS) for s in ("s2", "s3")])
    return s1, pool


def flags(pairs, s1, pool):
    """pairs with s1_id, cand_id (+ any columns) -> same rows plus bool 'veto' and 'country'."""
    p = (pairs.join(s1.rename({c: c + "_a" for c in COLS[1:]}).rename({"entity_id": "s1_id"}), on="s1_id", how="left")
              .join(pool.rename({c: c + "_b" for c in COLS[1:]}).rename({"entity_id": "cand_id"}), on="cand_id", how="left"))
    k = pl.col("addr_first_b").cast(pl.Int64, strict=False) - pl.col("addr_first_a").cast(pl.Int64, strict=False)
    v = ((pl.col("name_core_a") == pl.col("name_core_b")) & (pl.col("name_core_a") != "")
         & (MASK("addr_norm_a") == MASK("addr_norm_b")) & k.is_in(DECOY_K))
    return p.with_columns(v.fill_null(False).alias("veto"), pl.col("country_key_a").alias("country")).select(
        pairs.columns + ["veto", "country"])


def read_matches(path):
    m = pl.read_csv(path, separator="\t", infer_schema=False, quote_char=None).fill_null("")
    m.columns = ["s1_id", "ids"]
    pairs = m.with_columns(pl.col("ids").str.split(",")).explode("ids").filter(pl.col("ids") != "").rename({"ids": "cand_id"})
    return m.select("s1_id"), pairs


def write_matches(all_s1, pairs, dst):
    keep = pairs.group_by("s1_id").agg(pl.col("cand_id").sort().str.join(","))
    out = all_s1.join(keep, on="s1_id", how="left").with_columns(pl.col("cand_id").fill_null(""))
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for a, b in out.iter_rows():
            f.write(f"{a}\t{b}\n")
    return out.height


if __name__ == "__main__":
    slim, split, src, dst = sys.argv[1:5]
    all_s1, pairs = read_matches(src)
    p = flags(pairs, *load(slim, split))
    print(f"predicted pairs {p.height:,}; vetoed {p['veto'].sum():,} "
          f"({p.filter(pl.col('veto')).group_by('country').len().sort('country').rows()})")
    print(f"wrote {dst}: {write_matches(all_s1, p.filter(~pl.col('veto')), dst):,} rows")
