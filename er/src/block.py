"""CPU blocking: weighted rare-key matching, both directions.

Each record has keys (name tokens, their skeletons, a name prefix, address tokens,
numbers, house-number+street). A key's weight is its rarity within the country:
log(N / df). Keys held by more than MAX_DF records are dropped (too common to help).
Score(S1, cand) = sum of weights of shared keys.

Kept: top TOPK_FWD candidates per S1 per source (S2 and S3 separately)
    + top TOPK_REV S1s per S2/S3 record (reverse direction; helps exclusivity).
"""
import math
import time

import polars as pl

from . import config as C
from . import io_utils as io


def _explode(df, idx_name):
    return (df.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias(idx_name), "keys")
            .explode("keys").drop_nulls("keys")
            .with_columns(pl.col("keys").hash(seed=7).alias("key")).drop("keys"))


def block_country(split, country):
    t0 = time.time()
    q = pl.read_parquet(io.norm_path(split, "s1", country), columns=["entity_id", "keys"])
    p = pl.read_parquet(io.norm_path(split, "pool", country), columns=["entity_id", "src", "keys"])
    qk, pk = _explode(q, "qi"), _explode(p, "pi")
    n = q.height + p.height
    df = pl.concat([qk.select("key"), pk.select("key")]).group_by("key").len("df")
    df = df.filter((pl.col("df") >= 2) & (pl.col("df") <= C.MAX_DF)).with_columns(
        (math.log(n) - pl.col("df").cast(pl.Float64).log()).cast(pl.Float32).alias("w"))

    def top_keys(k, idx):
        return (k.join(df.select("key", "w"), on="key")
                .sort([idx, "w"], descending=[False, True])
                .group_by(idx, maintain_order=True).head(C.KEYS_PER_RECORD))

    qk, pk = top_keys(qk, "qi"), top_keys(pk, "pi")
    psrc = p.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("pi"), "src")
    fwd, rev = [], []
    for start in range(0, q.height, C.BLOCK_CHUNK):
        chunk = qk.filter((pl.col("qi") >= start) & (pl.col("qi") < start + C.BLOCK_CHUNK))
        pairs = (chunk.join(pk.select("pi", "key"), on="key")
                 .group_by(["qi", "pi"]).agg(pl.col("w").sum().alias("blk_score"),
                                             pl.len().cast(pl.UInt16).alias("blk_n")))
        pairs = pairs.join(psrc, on="pi")
        fwd.append(pairs.sort("blk_score", descending=True)
                   .group_by(["qi", "src"], maintain_order=True).head(C.TOPK_FWD))
        rev.append(pairs.sort("blk_score", descending=True)
                   .group_by("pi", maintain_order=True).head(C.TOPK_REV))
    fwd = pl.concat(fwd) if fwd else None
    rev = (pl.concat(rev).sort("blk_score", descending=True)
           .group_by("pi", maintain_order=True).head(C.TOPK_REV)) if rev else None
    cols = ["qi", "pi", "src", "blk_score", "blk_n"]
    cand = pl.concat([fwd.select(cols), rev.select(cols)]).unique(["qi", "pi"])
    cand = cand.with_columns(
        pl.col("blk_score").rank("ordinal", descending=True).over(["qi", "src"]).cast(pl.UInt16).alias("blk_rank"),
        pl.col("blk_score").rank("ordinal", descending=True).over("pi").cast(pl.UInt16).alias("blk_rrank"),
    )
    qid = q.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("qi"), pl.col("entity_id").alias("s1_id"))
    pid = p.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("pi"), pl.col("entity_id").alias("cand_id"))
    cand = cand.join(qid, on="qi").join(pid, on="pi").select(
        "s1_id", "cand_id", "src", "qi", "pi", "blk_score", "blk_n", "blk_rank", "blk_rrank")
    cand.write_parquet(io.cand_path("blk", split, country))
    print(f"  block {split} {country}: S1={q.height:,} pool={p.height:,} pairs={cand.height:,} "
          f"({cand.height / max(q.height, 1):.1f}/S1) in {time.time() - t0:.0f}s")
    return cand


def recall_report(split="train"):
    """Share of true pairs kept by each candidate source (train sample only).
    blk = CPU keys, emb = GPU embeddings, all = union actually fed to the model."""
    gt = pl.read_parquet(io.gt_pairs_path())
    for c in io.countries(split):
        q = pl.read_parquet(io.norm_path(split, "s1", c), columns=["entity_id"])
        g = gt.join(q.rename({"entity_id": "s1_id"}), on="s1_id")
        for kind in ("blk", "emb", "all"):
            path = io.cand_path(kind, split, c)
            if not path.exists():
                continue
            cand = pl.read_parquet(path, columns=["s1_id", "cand_id"])
            hit = g.join(cand, on=["s1_id", "cand_id"], how="semi").height
            print(f"  recall {c:8s} {kind}: {hit / max(g.height, 1):.4f} ({hit:,}/{g.height:,})  "
                  f"candidates per S1 = {cand.height / max(q.height, 1):.1f}")
