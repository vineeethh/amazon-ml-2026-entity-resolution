"""Mine token mappings from TRAIN true pairs (training data only - allowed).

Two sources of evidence:
 1. single swaps: exactly one token in S1 replaced by one token in the match
    (limited->ltd, maharashtra->mh, tx->texas, road->rd ...)
 2. native-script names: transliterated tokens aligned by position with the S1 name
    (praivet->pvt, saauth->south, globl->global ...)
A pair is accepted only if it is frequent AND looks like the same word:
 abbreviation (same first letter, short is a subsequence of long) or similar spelling.
Output: work/maps.json  {variant: canonical}
"""
import json
import random
from collections import Counter

import polars as pl
from rapidfuzz import fuzz

from . import config as C
from . import io_utils as io
from .normalize import BASE_MAP, TOK, canon, fold, has_nonlatin

BASE_FORMS = set(BASE_MAP) | set(BASE_MAP.values())


def is_abbrev(short, long):
    """ltd/limited, mh/maharashtra, rd/road - but NOT deletion typos like cre/care."""
    if len(short) > 0.6 * len(long) or short[0] != long[0]:
        return False
    it = iter(long)
    return all(ch in it for ch in short)


def mine(max_pairs=2_000_000):
    sample = io.load_sample()
    pairs = pl.read_parquet(io.gt_pairs_path()).join(
        sample.filter(pl.col("role") == "s1").select(pl.col("entity_id").alias("s1_id")), on="s1_id")
    if pairs.height > max_pairs:
        pairs = pairs.sample(max_pairs, seed=C.SEED)
    cols = ["entity_id", "business_name", "business_address"]
    s1 = pl.read_parquet(io.raw_path("train", "s1"), columns=cols)
    pool = pl.concat([pl.read_parquet(io.raw_path("train", s), columns=cols) for s in ("s2", "s3")])
    df = (pairs.join(s1.rename({c: c + "_a" for c in cols[1:]}).rename({"entity_id": "s1_id"}), on="s1_id")
          .join(pool.rename({c: c + "_b" for c in cols[1:]}).rename({"entity_id": "cand_id"}), on="cand_id"))

    # tokens go through BASE_MAP first (same rules as normalize), so a native 'praivet' is
    # compared with 'pvt' whether S1 wrote 'Private' or 'Pvt'
    memo = {}

    def toks(s, name):
        out = []
        for t in TOK.findall(fold(s)):
            if (t, name) not in memo:
                memo[(t, name)] = canon(t, BASE_MAP, name=name)
            out.append(memo[(t, name)])
        return out

    swaps, vocab = Counter(), Counter()
    for na, aa, nb, ab in zip(df["business_name_a"], df["business_address_a"],
                              df["business_name_b"], df["business_address_b"]):
        ta, tb = toks(na, True), toks(nb, True)
        xa, xb = toks(aa, False), toks(ab, False)
        vocab.update(ta)
        for x, y in ((ta, tb), (xa, xb)):
            sx, sy = set(x), set(y)
            r, a = sx - sy, sy - sx
            if len(r) == 1 and len(a) == 1:
                swaps[(next(iter(r)), next(iter(a)))] += 1
        vocab.update(xa)
        if has_nonlatin(nb) and len(ta) == len(tb):
            for x, y in zip(ta, tb):
                if x != y:
                    swaps[(x, y)] += 1

    mapping = {}
    for (a, b), n in swaps.most_common():
        if n < C.MIN_SWAP:
            break
        if a.isdigit() or b.isdigit():
            continue
        short, long = sorted((a, b), key=len)
        if len(short) < 2:                   # never map a word to one letter (nagar -> n)
            continue
        if is_abbrev(short, long):
            tgt, var = short, long
        elif min(len(a), len(b)) >= 4 and fuzz.ratio(a, b) >= 55:
            tgt, var = (a, b) if vocab[a] >= vocab[b] else (b, a)
            # spelling/transliteration fixes must point to a word that is common in clean S1 text
            if vocab[tgt] < C.MIN_SWAP or vocab[tgt] < 3 * vocab[var]:
                continue
        else:
            continue
        # BASE_MAP words and their canonical forms are never remapped (they may be targets)
        if var in BASE_FORMS:
            continue
        if var not in mapping and tgt != var:
            mapping[var] = tgt
    # resolve chains a->b->c
    for k in list(mapping):
        seen, v = {k}, mapping[k]
        while v in mapping and v not in seen:
            seen.add(v)
            v = mapping[v]
        mapping[k] = v
    (C.WORK / "maps.json").write_text(json.dumps(mapping, indent=0, sort_keys=True))
    shown = random.Random(0).sample(sorted(mapping.items()), min(25, len(mapping)))
    print(f"  mined {len(mapping):,} mappings, e.g. {shown}")
    return mapping
