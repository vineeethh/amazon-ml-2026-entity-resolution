"""Slim normalized copy of every record (pipeline cleaning, few columns) for local decoy analysis.
Chunked so an 8 GB machine copes. Output: <work>/slim/{split}_{src}.parquet"""
import os
import sys
import time

import polars as pl

sys.path.insert(0, sys.argv[1])            # repo/er
from src import normalize as N           # noqa: E402

DATA, WORK = sys.argv[2], os.environ["ER_WORK"]
os.makedirs(f"{WORK}/slim", exist_ok=True)
N.load_maps()
KEEP = ["entity_id", "country_key", "name_core", "name_norm", "addr_norm", "addr_first", "addr_nums", "is_native"]
for split in ("train", "test"):
    for src, fn in (("s1", "source1"), ("s2", "source2"), ("s3", "source3")):
        out = f"{WORK}/slim/{split}_{src}.parquet"
        if os.path.exists(out):
            continue
        t0 = time.time()
        raw = pl.read_csv(f"{DATA}/{split}/{split}_{fn}.tsv", separator="\t", quote_char=None, infer_schema=False,
                          encoding="utf8-lossy").with_columns(
            pl.col("country").str.strip_chars().str.to_lowercase().alias("country_key"))
        parts = [N.clean_frame(raw.slice(i, 400_000)).select(KEEP) for i in range(0, raw.height, 400_000)]
        pl.concat(parts).write_parquet(out)
        print(f"{split} {src}: {raw.height:,} rows in {time.time() - t0:.0f}s", flush=True)
        del raw, parts
gt = pl.read_csv(f"{DATA}/train/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
(gt.with_columns(pl.col("matched_entity_ids").fill_null("").str.split(",").alias("cand_id"))
   .explode("cand_id").with_columns(pl.col("cand_id").str.strip_chars())
   .filter(pl.col("cand_id") != "").select(pl.col("source1_entity_id").alias("s1_id"), "cand_id")
   .write_parquet(f"{WORK}/slim/train_gt.parquet"))
print("done")
