"""GPU stage (optional but recommended): multilingual embeddings.

1. encode the 'text' view of every S1 and pool record (fp16, L2-normalized) -> work/emb/*.npy
2. extra candidates: top EMB_TOPK_FWD per S1 per source + top EMB_TOPK_REV S1 per pool record
3. features.py later reads the .npy files to add emb_cos for every candidate pair

Model: C.EMB_MODEL (default intfloat/multilingual-e5-small, ~118M params, ~100 languages).
Check the license on the model card before use - the challenge needs MIT/Apache-2.0.
Runs on CUDA, on Apple Silicon (mps) or on CPU - see C.EMB_DEVICE.
Set ER_FAKE_EMB=1 to use a hashing encoder (no GPU/internet) for smoke tests.
"""
import os
import time
import zlib

import numpy as np
import polars as pl

from . import config as C
from . import io_utils as io

FAKE = os.environ.get("ER_FAKE_EMB") == "1"
_model = None


def device():
    import torch
    if C.EMB_DEVICE != "auto":
        return C.EMB_DEVICE
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _fake_encode(texts, dim=256):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        s = f"  {t}  "
        for j in range(len(s) - 2):
            out[i, zlib.crc32(s[j:j + 3].encode()) % dim] += 1.0
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out.astype(np.float16)


def encode(texts):
    global _model
    if FAKE:
        return _fake_encode(texts)
    from sentence_transformers import SentenceTransformer
    if _model is None:
        dev = device()
        _model = SentenceTransformer(C.EMB_MODEL, device=dev)
        if dev in ("cuda", "mps"):
            _model.half()
        print(f"  embedding model {C.EMB_MODEL} on {dev}", flush=True)
    prefix = "query: " if "e5" in C.EMB_MODEL else ""
    emb = _model.encode([prefix + t for t in texts], batch_size=C.EMB_BATCH,
                        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    return emb.astype(np.float16)


def encode_country(split, country):
    for role in ("s1", "pool"):
        out = io.emb_path(split, role, country)
        if out.exists():
            continue
        texts = pl.read_parquet(io.norm_path(split, role, country), columns=["text"])["text"].to_list()
        t0 = time.time()
        np.save(out, encode(texts))
        print(f"  encoded {split} {role} {country}: {len(texts):,} in {time.time() - t0:.0f}s "
              f"({len(texts) / max(time.time() - t0, 1e-6):,.0f}/s)")


def _topk_gpu(qe, pe, k, dev):
    """Exact top-k in two steps: best score per block of G pool rows, then top-k inside the
    k best blocks (they must contain the true top-k). torch.topk over millions of columns is
    ~30x slower and on mps returns WRONG results, so it only ever runs on a few thousand."""
    import torch
    n, d = pe.shape
    g = 1 << max(6, min(12, int(np.ceil(np.log2(np.sqrt(n / k))))))   # both topk widths ~sqrt(n*k)
    nb = -(-n // g)
    P = torch.zeros((nb * g, d), dtype=torch.float16, device=dev)     # zero rows pad the last block
    P[:n].copy_(torch.from_numpy(np.ascontiguousarray(pe, dtype=np.float16)))
    kb = min(k, nb)
    offs = torch.arange(g, device=dev)
    chunk = max(16, int(C.EMB_SCORE_GB * 1e9 // (2 * nb * g)))
    vals, idxs = [], []
    for s in range(0, qe.shape[0], chunk):
        Q = torch.from_numpy(np.ascontiguousarray(qe[s:s + chunk], dtype=np.float16)).to(dev)
        S = Q @ P.T
        S[:, n:] = -torch.inf                                        # padding never wins
        _, blk = torch.topk(S.view(S.shape[0], nb, g).amax(dim=2), kb, dim=1)
        cols = (blk.unsqueeze(2) * g + offs).reshape(S.shape[0], -1)
        v, j = torch.topk(torch.gather(S, 1, cols), k, dim=1)
        vals.append(v.float().cpu().numpy())
        idxs.append(torch.gather(cols, 1, j).cpu().numpy())
        if s == 0:
            _selfcheck(qe[:4], pe, vals[0][:4])
    del P
    getattr(torch, dev).empty_cache()
    return np.vstack(vals), np.vstack(idxs)


def _selfcheck(q, pe, v_gpu, rows=500_000):
    """Top-1 of a few queries recomputed exactly on the CPU. Stops the run on a GPU mismatch."""
    import torch
    best = np.full(len(q), -np.inf, dtype=np.float32)
    Q = torch.from_numpy(np.asarray(q, dtype=np.float32))
    for s in range(0, pe.shape[0], rows):
        sc = Q @ torch.from_numpy(np.asarray(pe[s:s + rows], dtype=np.float32)).T
        best = np.maximum(best, sc.max(dim=1).values.numpy())
    if not np.allclose(best, v_gpu[:, 0], atol=2e-2):
        raise RuntimeError(f"GPU top-k disagrees with CPU: {v_gpu[:, 0]} vs {best}. "
                           f"Rerun with ER_EMB_DEVICE=cpu for the search or report this.")


def _topk(qe, pe, k):
    """Top-k cosine of each row of qe against pe. torch on GPU (cuda/mps) if available, else numpy.
    Query chunks are sized so one score block stays ~C.EMB_SCORE_GB whatever the pool size."""
    k = min(k, pe.shape[0])
    try:
        dev = device()
    except ImportError:                                   # no torch installed: numpy on CPU
        dev = "cpu"
    if dev in ("cuda", "mps"):
        return _topk_gpu(qe, pe, k, dev)
    pf = pe.astype(np.float32)
    chunk = max(64, int(5e7 // pe.shape[0]))              # float32 scores: ~200 MB per block
    vals, idxs = [], []
    for s in range(0, qe.shape[0], chunk):
        sims = qe[s:s + chunk].astype(np.float32) @ pf.T
        i = np.argpartition(-sims, k - 1, axis=1)[:, :k].copy()   # copy: a view would keep the whole block alive
        vals.append(np.take_along_axis(sims, i, axis=1))
        idxs.append(i)
    return np.vstack(vals), np.vstack(idxs)


def emb_candidates(split, country):
    qe = np.load(io.emb_path(split, "s1", country))
    pe = np.load(io.emb_path(split, "pool", country))
    q = pl.read_parquet(io.norm_path(split, "s1", country), columns=["entity_id"])
    p = pl.read_parquet(io.norm_path(split, "pool", country), columns=["entity_id", "src"])
    src = p["src"].to_numpy()
    parts = []
    for s in ("s2", "s3"):                     # forward, per source
        sel = np.where(src == s)[0]
        if len(sel) == 0:
            continue
        v, i = _topk(qe, pe[sel], C.EMB_TOPK_FWD)
        parts.append(pl.DataFrame({"qi": np.repeat(np.arange(qe.shape[0]), v.shape[1]).astype(np.uint32),
                                   "pi": sel[i.ravel()].astype(np.uint32), "emb_cos": v.ravel().astype(np.float32)}))
    v, i = _topk(pe, qe, C.EMB_TOPK_REV)       # reverse
    parts.append(pl.DataFrame({"qi": i.ravel().astype(np.uint32),
                               "pi": np.repeat(np.arange(pe.shape[0]), v.shape[1]).astype(np.uint32),
                               "emb_cos": v.ravel().astype(np.float32)}))
    cand = pl.concat(parts).unique(["qi", "pi"])
    cand = cand.join(q.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("qi"),
                              pl.col("entity_id").alias("s1_id")), on="qi")
    cand = cand.join(p.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("pi"),
                              pl.col("entity_id").alias("cand_id"), "src"), on="pi")
    cand.select("s1_id", "cand_id", "src", "qi", "pi", "emb_cos").write_parquet(io.cand_path("emb", split, country))
    print(f"  emb candidates {split} {country}: {cand.height:,}")


def pair_cos(split, country, qi, pi, chunk=250_000):
    """Cosine for given index arrays (uses saved embeddings, memory-mapped: test pools are GBs)."""
    qe = np.load(io.emb_path(split, "s1", country), mmap_mode="r")
    pe = np.load(io.emb_path(split, "pool", country), mmap_mode="r")
    out = np.empty(len(qi), dtype=np.float32)
    for s in range(0, len(qi), chunk):
        a = np.asarray(qe[qi[s:s + chunk]], dtype=np.float32)
        b = np.asarray(pe[pi[s:s + chunk]], dtype=np.float32)
        out[s:s + chunk] = (a * b).sum(1)
    return out
