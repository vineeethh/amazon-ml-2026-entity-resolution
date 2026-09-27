"""Synthetic test-like decoys for the train pool.

Test pools hold ~1.08 more S2/S3 records per S1 than train (5.75 vs 4.67), mostly near-copies of a
business: house number shifted up by a small amount (2313 -> 2314) and/or one name word changed or added
('SRI Services' -> 'SRI Spices', 'Sam Trading' -> 'Sam Trading Exports'). Train has them 4-8x more
rarely, so every stage fitted on train over-trusts them (lockbox 0.985 vs leaderboard 0.955).
For ~DECOY_RATE of the sampled S1s, one decoy is built from the raw text of a random true copy (the S1
record itself for singletons) and written to work/raw/train_decoys.parquet. normalize adds it to the train
pool with no ground-truth link, so blocking, features, both stages, the cross-encoder, rule tuning and the
lockbox all see test-like decoy density. Same generator as rerank.make_decoy, applied to raw text so the
decoys go through the same cleaning as real records.
"""
import re

import numpy as np
import polars as pl

from . import config as C
from . import io_utils as io
from .normalize import COUNTRY_WORDS, HONOR, LEGAL, NAME_STOP, has_nonlatin

NUM = re.compile(r"\d+")
SKIP = LEGAL | HONOR | NAME_STOP | COUNTRY_WORDS
COLS = ["entity_id", "business_name", "business_address", "country_key"]


def _vocab(names):
    """Frequent train S1 name words: what decoys add to or swap into a name."""
    w = names.fill_null("").str.to_lowercase().str.extract_all(r"[a-z]{3,}").explode().drop_nulls()
    w = w.filter(~w.is_in(sorted(SKIP)))
    return [x.capitalize() for x in w.value_counts(sort=True).head(400)[w.name].to_list()]


def _is_core(tok):
    t = re.sub(r"[^a-z]", "", tok.lower())
    return bool(t) and t not in SKIP


def make_decoy(name, addr, rng, vocab):
    """(name, address) of a near-copy of another business, or None if nothing could be changed.
    55% house number only, 20% both, 25% name word only (name only when the address has no number)."""
    kind = rng.random()
    m = NUM.search(addr)
    changed = False
    if m and kind < 0.75:
        addr = addr[:m.start()] + str(int(m.group()) + int(rng.integers(1, 26))) + addr[m.end():]
        changed = True
    if (not m or kind >= 0.55) and not has_nonlatin(name):
        toks = name.split()
        word = vocab[int(rng.integers(len(vocab)))]
        core = [i for i, t in enumerate(toks) if _is_core(t)]
        if core and rng.random() < 0.5:
            toks[core[int(rng.integers(len(core)))]] = word
        else:
            toks.insert(int(rng.integers(1, len(toks) + 1)) if toks else 0, word)
        name = " ".join(toks)
        changed = True
    return (name, addr) if changed else None


def make():
    out = io.decoy_path()
    if C.DECOY_RATE <= 0 or out.exists():
        return
    rng = np.random.default_rng(C.SEED + 7)
    s1 = io.load_sample().filter(pl.col("role") == "s1").select(pl.col("entity_id").alias("s1_id"))
    n_s1 = s1.height
    s1 = s1.filter(pl.Series(rng.random(s1.height) < C.DECOY_RATE))
    gold = pl.read_parquet(io.gt_pairs_path()).join(s1, on="s1_id", how="semi")
    one = (gold.with_columns(pl.Series("u", rng.random(gold.height))).sort("u")
           .unique("s1_id", keep="first").select("s1_id", "cand_id"))
    pool = pl.concat([pl.read_parquet(io.raw_path("train", s), columns=COLS).with_columns(pl.lit(s).alias("src"))
                      for s in ("s2", "s3")])
    raw1 = pl.read_parquet(io.raw_path("train", "s1"), columns=COLS)
    base = (s1.join(one, on="s1_id", how="left")
            .join(pool.rename({"entity_id": "cand_id"}), on="cand_id", how="left")
            .join(raw1.rename({"entity_id": "s1_id", "business_name": "n1", "business_address": "a1",
                               "country_key": "c1"}), on="s1_id", how="left"))
    vocab = _vocab(raw1["business_name"])
    rows = {k: [] for k in ("entity_id", "business_name", "business_address", "country_key", "src")}
    for cid, n, a, c, s, n1, a1, c1 in base.select("cand_id", "business_name", "business_address", "country_key",
                                                   "src", "n1", "a1", "c1").iter_rows():
        if cid is None or c is None:                 # singleton (or copy not found): decoy of the S1 itself
            n, a, c, s = n1, a1, c1, ("s2" if rng.random() < 0.5 else "s3")
        d = make_decoy(n or "", a or "", rng, vocab)
        if d is None or c is None:
            continue
        rows["entity_id"].append(f"{s.upper()}-DECOY-{len(rows['entity_id']):07d}")
        rows["business_name"].append(d[0])
        rows["business_address"].append(d[1])
        rows["country_key"].append(c)
        rows["src"].append(s)
    df = pl.DataFrame(rows, schema={k: pl.String for k in rows})
    df.write_parquet(out)
    by = df.group_by("country_key", "src").len().sort("country_key", "src").rows()
    print(f"  decoys: {df.height:,} synthetic records for the train pool ({df.height / max(n_s1, 1):.2f} per "
          f"sampled S1; by country/source {by})")
