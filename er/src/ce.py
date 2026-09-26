"""Cross-encoder: a small multilingual transformer that reads both records together and scores
whether they are the same business. String ratios and embeddings see 'SRI Services' vs 'SRI Spices'
or '2313' vs '2314' as near-identical; a model that reads the pair jointly can learn which small
differences are noise (typos, transliteration, abbreviations) and which mean another business.

Model: C.CE_MODEL, default sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
(Apache-2.0, 118M parameters, 50+ languages), fine-tuned here with a 1-logit head.
Data (split so the score is honest for the stacked model in stack.py):
  - trained on train-sample folds 0-1 pairs with stage-1 p1 >= CE_P_MIN (plus a few easy ones),
    non-matches weighted by the test-decoy weights w;
  - scores every pair with p1 >= CE_P_MIN in folds 2-4, the lockbox and test.
Pairs below CE_P_MIN keep ce = null (the same rule on train and test).
"""
import math
import os
import time

import numpy as np
import polars as pl

from . import config as C
from . import io_utils as io

MODEL = os.environ.get("ER_CE_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
MAX_LEN = 96
P_MIN = float(os.environ.get("ER_CE_P_MIN", 0.02))
TRAIN_PAIRS = int(os.environ.get("ER_CE_TRAIN_PAIRS", 1_200_000))
TRAIN_MIN = float(os.environ.get("ER_CE_TRAIN_MIN", 30))      # minutes: training stops at this budget
BATCH = int(os.environ.get("ER_CE_BATCH", 256))
DIR = C.WORK / "ce"
STACK = C.WORK / "stack"


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pair_texts(split, pairs):
    """'name | address' for both sides of each (s1_id, cand_id, country) row, in row order."""
    a, b = np.full(pairs.height, "", dtype=object), np.full(pairs.height, "", dtype=object)
    pairs = pairs.with_row_index("_r")
    for c in pairs["country"].unique().to_list():
        sub = pairs.filter(pl.col("country") == c)
        txt = lambda role: pl.read_parquet(io.norm_path(split, role, c), columns=["entity_id", "name_norm", "addr_norm"]
                                           ).select(pl.col("entity_id"), pl.concat_str(pl.col("name_norm"), pl.lit(" | "),
                                                                                       pl.col("addr_norm")).alias("t"))
        s = sub.join(txt("s1").rename({"entity_id": "s1_id", "t": "ta"}), on="s1_id", how="left") \
               .join(txt("pool").rename({"entity_id": "cand_id", "t": "tb"}), on="cand_id", how="left")
        r = s["_r"].to_numpy()
        a[r] = s["ta"].fill_null("").to_numpy()
        b[r] = s["tb"].fill_null("").to_numpy()
    return a.tolist(), b.tolist()


def _load(path_or_name, dev):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(path_or_name, num_labels=1,
                                                               ignore_mismatched_sizes=True).to(dev)
    return tok, model


def _parallel(model, dev):
    import torch
    if dev == "cuda" and torch.cuda.device_count() > 1:
        print(f"  ce: using {torch.cuda.device_count()} GPUs")
        return torch.nn.DataParallel(model)
    return model


def train():
    import torch
    t0 = time.time()
    p = pl.read_parquet(STACK / "p1_train.parquet")
    src = p.filter(pl.col("fold").is_in([0, 1]))
    hard = src.filter(pl.col("p1") >= P_MIN)
    easy = src.filter(pl.col("p1") < P_MIN)
    easy = easy.sample(min(easy.height, max(hard.height // 10, 1)), seed=1)
    d = pl.concat([hard, easy])
    if d.height > TRAIN_PAIRS:
        d = d.sample(TRAIN_PAIRS, seed=1)
    d = d.sample(fraction=1.0, shuffle=True, seed=2)
    a, b = pair_texts("train", d)
    y = torch.tensor(d["label"].to_numpy().astype(np.float32))
    w = torch.tensor(np.where(d["label"].to_numpy() == 1, 1.0, d["w"].to_numpy()).astype(np.float32))
    dev = _device()
    tok, model = _load(MODEL, dev)
    net = _parallel(model, dev)
    net.train()
    steps = math.ceil(d.height / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    print(f"  ce: model {MODEL} on {dev}; {d.height:,} training pairs ({int(y.sum()):,} matches), "
          f"{steps:,} steps of {BATCH}, budget {TRAIN_MIN:.0f} min")
    done, run_loss = 0, 0.0
    for s in range(steps):
        i, j = s * BATCH, min((s + 1) * BATCH, d.height)
        enc = tok(a[i:j], b[i:j], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logit = net(**enc).logits.float().squeeze(-1)
        ww = w[i:j].to(dev)
        loss = (lossf(logit, y[i:j].to(dev)) * ww).sum() / ww.sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        done, run_loss = j, 0.98 * run_loss + 0.02 * float(loss) if s else float(loss)
        if s % 500 == 0 or s == steps - 1:
            print(f"  ce: step {s:,}/{steps:,}  loss {run_loss:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if time.time() - t0 > TRAIN_MIN * 60:
            print(f"  ce: time budget reached after {done:,} pairs")
            break
    DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DIR)
    tok.save_pretrained(DIR)
    print(f"  ce: trained on {done:,} pairs in {(time.time() - t0) / 60:.1f} min -> {DIR}")


def _score_pairs(tok, net, dev, a, b, bs=1024):
    import torch
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])   # similar lengths per batch: less padding
    out = np.empty(len(a), dtype=np.float32)
    amp = dev == "cuda"
    with torch.no_grad():
        for s in range(0, len(a), bs):
            idx = order[s:s + bs]
            enc = tok([a[k] for k in idx], [b[k] for k in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logit = net(**enc).logits.float().squeeze(-1)
            out[idx] = torch.sigmoid(logit).cpu().numpy()
    return out


def score():
    t0 = time.time()
    dev = _device()
    tok, model = _load(str(DIR), dev)
    model.eval()
    net = _parallel(model, dev)
    for split, path, cond in [("train", STACK / "p1_train.parquet", pl.col("fold") != 0),
                              ("test", STACK / "p1_test.parquet", pl.lit(True))]:
        p = pl.read_parquet(path)
        if split == "train":
            p = p.filter(~pl.col("fold").is_in([0, 1]))
        sel = p.filter(cond & (pl.col("p1") >= P_MIN)).select("s1_id", "cand_id", "country")
        t1 = time.time()
        a, b = pair_texts(split, sel)
        ce = _score_pairs(tok, net, dev, a, b)
        sel.with_columns(pl.Series("ce", ce)).write_parquet(STACK / f"ce_{split}.parquet")
        print(f"  ce: scored {sel.height:,} {split} pairs in {(time.time() - t1) / 60:.1f} min "
              f"({sel.height / max(time.time() - t1, 1e-6):,.0f}/s); mean score {ce.mean():.3f}")
    print(f"  ce: scoring done in {(time.time() - t0) / 60:.1f} min")
