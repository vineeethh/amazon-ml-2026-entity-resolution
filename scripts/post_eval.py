"""After a round-3 run: score the house-number veto (veto.py) on the run's labelled lockbox, then apply it to the
run's stage-2 test output.
usage: python post_eval.py <code_dir with src/> <run_dir> <slim_dir> <out_dir>
<run_dir> holds the run's p2_lock.parquet, rule_s2.json and s2_matching_results.tsv.gz."""
import gzip
import json
import os
import shutil
import sys

import polars as pl

code, run, slim, out = sys.argv[1:5]
sys.path.insert(0, code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import stack  # noqa: E402
import veto  # noqa: E402

os.makedirs(out, exist_ok=True)
lock = pl.read_parquet(f"{run}/p2_lock.parquet")
cfg = json.load(open(f"{run}/rule_s2.json"))["rule"]
gold_n = pl.read_parquet(f"{slim}/train_gt.parquet").group_by("s1_id").len("ng")
ids = lock["s1_id"].unique().to_list()
sel = stack.select(lock, cfg)                 # the run's rule (its no-match tau is not saved, so it is left out)
fl = veto.flags(sel.select("s1_id", "cand_id", "label", "w", "p"), *veto.load(slim, "train"))
print(f"LOCKBOX: {len(ids):,} S1 with candidates, rule {cfg}, {sel.height:,} predicted pairs")
print("  vetoed predicted pairs by label (0 = decoy removed, good; 1 = true match lost):",
      fl.filter(pl.col("veto")).group_by("label").len().sort("label").rows())
b, a = stack.f05(fl, ids, gold_n)[1], stack.f05(fl.filter(~pl.col("veto")), ids, gold_n)[1]
print(f"  macro F0.5 without veto {b:.5f} | with veto {a:.5f} | change {a - b:+.5f}")
for c in sorted(lock["country"].unique().to_list()):
    ci = lock.filter(pl.col("country") == c)["s1_id"].unique().to_list()
    x = fl.filter(pl.col("s1_id").is_in(ci))
    print(f"    {c}: {stack.f05(x, ci, gold_n)[1]:.5f} -> {stack.f05(x.filter(~pl.col('veto')), ci, gold_n)[1]:.5f}")

src = f"{out}/s2_matching_results.tsv"
with gzip.open(f"{run}/s2_matching_results.tsv.gz", "rb") as f, open(src, "wb") as g:
    shutil.copyfileobj(f, g)
all_s1, pairs = veto.read_matches(src)
tf = veto.flags(pairs, *veto.load(slim, "test"))
print(f"TEST: {tf.height:,} predicted pairs; vetoed {tf['veto'].sum():,} "
      f"(by country {tf.filter(pl.col('veto')).group_by('country').len().sort('country').rows()})")
n = veto.write_matches(all_s1, tf.filter(~pl.col("veto")), f"{out}/s2veto_matching_results.tsv")
print(f"  wrote s2veto_matching_results.tsv: {n:,} rows")
