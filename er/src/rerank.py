"""Alternative approach: neural retrieve-and-rerank (independent of the GBDT pipeline in stack.py).

No hand-made similarity features: two fine-tuned transformers do the matching.
  bi_train   fine-tune a bi-encoder (ER_BI_MODEL, default intfloat/multilingual-e5-small, MIT) on
             train pairs: S1 text -> text of one of its true S2/S3 copies, in-batch negatives, both ways
  bi_encode  embed every S1 and pool record (train sample + test) with the tuned bi-encoder
  retrieve   candidates per country: top ER_RR_K_FWD per source (S1 -> S2, S1 -> S3) plus reverse
             top ER_RR_K_REV (pool record -> S1), at most ER_RR_CAP per S1; prints candidate recall
  rr_train   fine-tune a cross-encoder (ER_RR_MODEL, default FacebookAI/xlm-roberta-base, MIT) that
             reads (S1 text, candidate text) together: real matches, retrieved non-matches, and
             synthetic decoys at the test rate - a true copy with its house number shifted up by 1-25
             and/or one name word changed or added, the pattern measured in the test pools
  rr_score   score the lockbox (+ synthetic decoys: the test-like validation) and every test candidate
  decide     isotonic calibration and decision rule chosen on half of the lockbox, reported on the other
             half; one S1 per record; writes output_rr/ (matching_results.tsv, candidate_pairs.tsv)
             and work/rr/rr_test_scores.parquet (pair probabilities, for ensembling)
Record text: 'name_norm | addr_norm' from normalize.py (transliterated, abbreviations mapped).
Run after `python -m src.run prepare` and `normalize` (both splits):  python -m src.rerank <stage>
scripts/kaggle_rerank.sh runs everything on a Kaggle GPU; see docs/RERANK_APPROACH.md.
"""
import math
import os
import re
import sys
import time

import numpy as np
import polars as pl

from . import config as C
from . import io_utils as io

BI_MODEL = os.environ.get("ER_BI_MODEL", "intfloat/multilingual-e5-small")
RR_MODEL = os.environ.get("ER_RR_MODEL", "FacebookAI/xlm-roberta-base")
BI_MAXLEN, RR_MAXLEN = 64, 128
BI_BATCH = int(os.environ.get("ER_BI_BATCH", 256))
BI_PAIRS = int(os.environ.get("ER_BI_PAIRS", 1_000_000))
BI_MIN = float(os.environ.get("ER_BI_MIN", 45))          # training time budget, minutes
BI_TEMP = 0.05
K_FWD = int(os.environ.get("ER_RR_K_FWD", 6))
K_REV = int(os.environ.get("ER_RR_K_REV", 2))
RR_CAP = int(os.environ.get("ER_RR_CAP", 14))              # candidates kept per S1 (train max true copies: 11)
RR_BATCH = int(os.environ.get("ER_RR_BATCH", 64))
RR_POS = int(os.environ.get("ER_RR_POS", 500_000))
RR_NEG = int(os.environ.get("ER_RR_NEG", 600_000))
RR_MIN = float(os.environ.get("ER_RR_MIN", 75))
RR_EPOCHS = int(os.environ.get("ER_RR_EPOCHS", 1))
DECOY_RATE = float(os.environ.get("ER_DECOY_RATE", 0.9))  # synthetic decoys per S1 (test: ~1 extra record per S1)
DIR = C.WORK / "rr"
PREFIX = "query: " if "e5" in BI_MODEL else ""


def say(msg):
    print(msg, flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / "report.txt", "a") as f:
        f.write(msg + "\n")


# ---------------------------------------------------------------- helpers
def texts(split, role, c):
    d = pl.read_parquet(io.norm_path(split, role, c), columns=["entity_id", "name_norm", "addr_norm"])
    return d.select("entity_id", pl.concat_str([pl.col("name_norm").fill_null(""), pl.col("addr_norm").fill_null("")],
                                               separator=" | ").alias("t"))


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def _wrap(module, dev):
    import torch
    if dev == "cuda" and torch.cuda.device_count() > 1:
        return torch.nn.DataParallel(module)
    return module


def _modules():
    import torch

    class Pooler(torch.nn.Module):
        """Mean-pooled, L2-normalized sentence embedding (e5 style); returns a tensor for DataParallel."""
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, **kw):
            h = self.m(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            e = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            return torch.nn.functional.normalize(e.float(), dim=-1)

    class Scorer(torch.nn.Module):
        """Cross-encoder logit for a (S1, candidate) pair."""
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, **kw):
            return self.m(input_ids=input_ids, attention_mask=attention_mask, **kw).logits.float().squeeze(-1)
    return Pooler, Scorer


def _sched(opt, steps):
    import torch
    warm = max(1, steps // 20)
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))


def _gold_pairs():
    gt = pl.read_parquet(io.gt_pairs_path())
    return gt.rename({gt.columns[0]: "s1_id", gt.columns[1]: "cand_id"}).select("s1_id", "cand_id")


def _sample_s1(folds):
    s = io.load_sample().filter(pl.col("role") == "s1")
    s = s.filter(pl.col("fold").is_in(folds))
    return s.select(pl.col("entity_id").alias("s1_id"), pl.col("country_key").alias("country"), "fold")


def _pair_text(split, pairs):
    """Add ta (S1 text) and tb (candidate text) to pairs with s1_id, cand_id, country (row order kept)."""
    out = []
    pairs = pairs.with_row_index("_r")
    for c in pairs["country"].unique().to_list():
        sub = pairs.filter(pl.col("country") == c)
        sub = sub.join(texts(split, "s1", c).rename({"entity_id": "s1_id", "t": "ta"}), on="s1_id", how="left")
        sub = sub.join(texts(split, "pool", c).rename({"entity_id": "cand_id", "t": "tb"}), on="cand_id", how="left")
        out.append(sub)
    return pl.concat(out).sort("_r").drop("_r").with_columns(pl.col("ta").fill_null(""), pl.col("tb").fill_null(""))


# ---------------------------------------------------------------- synthetic decoys (test pattern)
NUM = re.compile(r"\b\d+\b")


def _vocab():
    """Frequent core-name words of the train sample: what decoys add to or swap in a name."""
    parts = [pl.read_parquet(io.norm_path("train", r, c), columns=["name_core"])
             for r in ("s1", "pool") for c in io.countries("train")]
    w = pl.concat(parts)["name_core"].str.split(" ").explode().drop_nulls()
    w = w.filter(w.str.len_chars() > 2)
    return w.value_counts(sort=True).head(400).to_series().to_list()


def make_decoy(text, rng, vocab):
    """A near-copy of another business: house number shifted up by 1-25 and/or one name word changed/added."""
    name, _, addr = text.partition(" | ")
    kind = rng.random()
    m = NUM.search(addr)
    if m and kind < 0.75:
        addr = addr[:m.start()] + str(int(m.group()) + int(rng.integers(1, 26))) + addr[m.end():]
    if not m or kind >= 0.55:
        toks = name.split()
        word = vocab[int(rng.integers(len(vocab)))]
        if toks and rng.random() < 0.5:
            toks[int(rng.integers(len(toks)))] = word
        else:
            toks.insert(int(rng.integers(len(toks) + 1)), word)
        name = " ".join(toks)
    return f"{name} | {addr}"


def synthetic_decoys(split, s1, seed):
    """One decoy for ~DECOY_RATE of the given S1s, built from a random true copy (or the S1 itself)."""
    rng = np.random.default_rng(seed)
    vocab = _vocab()
    pick = s1.filter(pl.Series(rng.random(s1.height) < DECOY_RATE))
    gold = _gold_pairs().join(pick.select("s1_id", "country"), on="s1_id")
    one = gold.with_columns(pl.Series("u", rng.random(gold.height))).sort("u").unique("s1_id", keep="first")
    base = pick.join(one.select("s1_id", "cand_id"), on="s1_id", how="left")
    base = _pair_text(split, base.with_columns(pl.col("cand_id").fill_null("")))
    src = [tb if cid else ta for ta, tb, cid in base.select("ta", "tb", "cand_id").iter_rows()]
    dec = [make_decoy(t, rng, vocab) for t in src]
    return base.select("s1_id", "country", "ta").with_columns(
        pl.Series("tb", dec), pl.format("SYN-{}", pl.int_range(pl.len())).alias("cand_id"),
        pl.lit("syn").alias("src"), pl.lit(0, dtype=pl.Int8).alias("label"))


# ---------------------------------------------------------------- 1. bi-encoder
def bi_train():
    import torch
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    s1 = _sample_s1([0, 1, 2, 3, 4])
    pairs = _gold_pairs().join(s1.select("s1_id", "country"), on="s1_id")
    rng = np.random.default_rng(7)
    # round-robin order (1st copy of every S1, then 2nd copies, ...): few same-S1 pairs in one batch
    pairs = pairs.with_columns(pl.Series("u", rng.random(pairs.height)))
    pairs = pairs.with_columns(pl.col("u").rank().over("s1_id").alias("r")).sort(["r", "u"]).head(BI_PAIRS)
    pairs = _pair_text("train", pairs)
    a = [PREFIX + x for x in pairs["ta"].to_list()]
    b = [PREFIX + x for x in pairs["tb"].to_list()]
    dev = _device()
    Pooler, _ = _modules()
    tok = AutoTokenizer.from_pretrained(BI_MODEL)
    base = AutoModel.from_pretrained(BI_MODEL).to(dev)
    net = _wrap(Pooler(base), dev)
    net.train()
    steps = math.ceil(len(a) / BI_BATCH)
    opt = torch.optim.AdamW(base.parameters(), lr=5e-5, weight_decay=0.01)
    sched = _sched(opt, steps)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce = torch.nn.CrossEntropyLoss()
    say(f"bi_train: {BI_MODEL} on {dev}; {len(a):,} pairs, {steps:,} steps of {BI_BATCH}, budget {BI_MIN:.0f} min")
    run = None
    for s in range(steps):
        i, j = s * BI_BATCH, min((s + 1) * BI_BATCH, len(a))
        if j - i < 2:
            break
        ea = tok(a[i:j], truncation=True, max_length=BI_MAXLEN, padding=True, return_tensors="pt").to(dev)
        eb = tok(b[i:j], truncation=True, max_length=BI_MAXLEN, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            qa, qb = net(**ea), net(**eb)
        sim = qa @ qb.T / BI_TEMP
        lab = torch.arange(sim.shape[0], device=sim.device)
        loss = (ce(sim, lab) + ce(sim.T, lab)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = float(loss) if run is None else 0.98 * run + 0.02 * float(loss)
        if s % 500 == 0 or s == steps - 1:
            say(f"  bi step {s:,}/{steps:,} loss {run:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if time.time() - t0 > BI_MIN * 60:
            say(f"  bi: time budget reached at step {s:,}")
            break
    (DIR / "bi").mkdir(parents=True, exist_ok=True)
    base.save_pretrained(DIR / "bi")
    tok.save_pretrained(DIR / "bi")
    say(f"bi_train done in {(time.time() - t0) / 60:.1f} min")


def _encode(net, tok, dev, txt, bs=1024):
    import torch
    order = np.argsort([len(x) for x in txt])
    out = None
    amp = dev == "cuda"
    with torch.no_grad():
        for s in range(0, len(txt), bs):
            idx = order[s:s + bs]
            enc = tok([PREFIX + txt[k] for k in idx], truncation=True, max_length=BI_MAXLEN, padding=True,
                      return_tensors="pt").to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                e = net(**enc)
            e = e.cpu().numpy().astype(np.float16)
            if out is None:
                out = np.zeros((len(txt), e.shape[1]), dtype=np.float16)
            out[idx] = e
    return out


def bi_encode():
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    dev = _device()
    Pooler, _ = _modules()
    tok = AutoTokenizer.from_pretrained(DIR / "bi")
    net = _wrap(Pooler(AutoModel.from_pretrained(DIR / "bi").to(dev)), dev)
    net.eval()
    for split in ("train", "test"):
        for c in io.countries(split):
            for role in ("s1", "pool"):
                t = texts(split, role, c)["t"].to_list()
                t1 = time.time()
                np.save(DIR / f"emb_{split}_{role}_{c}.npy", _encode(net, tok, dev, t))
                say(f"  encoded {split} {role} {c}: {len(t):,} in {time.time() - t1:.0f}s")
    say(f"bi_encode done in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- 2. candidates
def retrieve():
    from .embed import _topk
    t0 = time.time()
    for split in ("train", "test"):
        for c in io.countries(split):
            qe = np.load(DIR / f"emb_{split}_s1_{c}.npy")
            pe = np.load(DIR / f"emb_{split}_pool_{c}.npy")
            q = pl.read_parquet(io.norm_path(split, "s1", c), columns=["entity_id"])["entity_id"]
            p = pl.read_parquet(io.norm_path(split, "pool", c), columns=["entity_id", "src"])
            src = p["src"].to_numpy()
            parts = []
            for s in ("s2", "s3"):
                sel = np.where(src == s)[0]
                if len(sel) == 0:
                    continue
                v, i = _topk(qe, pe[sel], K_FWD)
                parts.append(pl.DataFrame({"qi": np.repeat(np.arange(qe.shape[0]), v.shape[1]).astype(np.uint32),
                                           "pi": sel[i.ravel()].astype(np.uint32), "cos": v.ravel().astype(np.float32)}))
            v, i = _topk(pe, qe, K_REV)
            parts.append(pl.DataFrame({"qi": i.ravel().astype(np.uint32),
                                       "pi": np.repeat(np.arange(pe.shape[0]), v.shape[1]).astype(np.uint32),
                                       "cos": v.ravel().astype(np.float32)}))
            cand = pl.concat(parts).group_by(["qi", "pi"]).agg(pl.col("cos").max())
            cand = cand.filter(pl.col("cos").rank("ordinal", descending=True).over("qi") <= RR_CAP)
            cand = cand.with_columns(pl.Series("s1_id", q.gather(cand["qi"])), pl.Series("cand_id", p["entity_id"].gather(cand["pi"])),
                                     pl.Series("src", p["src"].gather(cand["pi"])), pl.lit(c).alias("country"))
            cand.select("s1_id", "cand_id", "src", "country", "cos").write_parquet(DIR / f"cand_{split}_{c}.parquet")
            say(f"  candidates {split} {c}: {cand.height:,} ({cand.height / qe.shape[0]:.1f} per S1)")
    # recall of the candidate lists on the train sample (all folds, and lockbox)
    s1 = _sample_s1([-1, 0, 1, 2, 3, 4])
    gold = _gold_pairs().join(s1, on="s1_id")
    cand = pl.concat([pl.read_parquet(DIR / f"cand_train_{c}.parquet") for c in io.countries("train")])
    hit = gold.join(cand.select("s1_id", "cand_id"), on=["s1_id", "cand_id"], how="semi")
    for c in sorted(gold["country"].unique().to_list()):
        g, h = gold.filter(pl.col("country") == c), hit.filter(pl.col("country") == c)
        say(f"  candidate recall train {c}: {h.height / max(g.height, 1):.4f} ({h.height:,}/{g.height:,})")
    say(f"retrieve done in {(time.time() - t0) / 60:.1f} min")


def _cands(split, s1=None):
    cand = pl.concat([pl.read_parquet(DIR / f"cand_{split}_{c}.parquet") for c in io.countries(split)])
    if s1 is not None:
        cand = cand.join(s1.select("s1_id"), on="s1_id", how="semi")
    return cand


# ---------------------------------------------------------------- 3. cross-encoder
def rr_train():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t0 = time.time()
    rng = np.random.default_rng(11)
    s1 = _sample_s1([0, 1, 2, 3, 4])
    gold = _gold_pairs().join(s1.select("s1_id", "country"), on="s1_id").with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    cand = _cands("train", s1).join(gold.select("s1_id", "cand_id", "label"), on=["s1_id", "cand_id"], how="left") \
        .with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    pos = gold.select("s1_id", "cand_id", "country", "label")                # every true pair, retrieved or not
    pos = pos.sample(min(pos.height, RR_POS), seed=1)
    neg = cand.filter(pl.col("label") == 0).sort("cos", descending=True)      # hardest retrieved non-matches first
    neg = neg.with_columns(pl.col("cos").rank("ordinal", descending=True).over("s1_id").alias("rk")).filter(pl.col("rk") <= 4)
    neg = neg.sample(min(neg.height, RR_NEG), seed=2).select("s1_id", "cand_id", "country", "label")
    real = _pair_text("train", pl.concat([pos, neg]))
    syn = synthetic_decoys("train", s1, seed=3).select("s1_id", "cand_id", "country", "label", "ta", "tb")
    d = pl.concat([real.select(syn.columns), syn]).sample(fraction=1.0, shuffle=True, seed=4)
    a, b = d["ta"].to_list(), d["tb"].to_list()
    y = torch.tensor(d["label"].to_numpy().astype(np.float32))
    dev = _device()
    _, Scorer = _modules()
    tok = AutoTokenizer.from_pretrained(RR_MODEL)
    base = AutoModelForSequenceClassification.from_pretrained(RR_MODEL, num_labels=1, ignore_mismatched_sizes=True).to(dev)
    net = _wrap(Scorer(base), dev)
    net.train()
    steps = math.ceil(len(a) / RR_BATCH) * RR_EPOCHS
    opt = torch.optim.AdamW(base.parameters(), lr=2e-5, weight_decay=0.01)
    sched = _sched(opt, steps)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lossf = torch.nn.BCEWithLogitsLoss()
    say(f"rr_train: {RR_MODEL} on {dev}; {len(a):,} pairs = {pos.height:,} matches + {neg.height:,} retrieved non-matches "
        f"+ {syn.height:,} synthetic decoys; {steps:,} steps of {RR_BATCH}, budget {RR_MIN:.0f} min")
    run, s, stop = None, 0, False
    per = math.ceil(len(a) / RR_BATCH)
    for ep in range(RR_EPOCHS):
        for k in range(per):
            i, j = k * RR_BATCH, min((k + 1) * RR_BATCH, len(a))
            enc = tok(a[i:j], b[i:j], truncation=True, max_length=RR_MAXLEN, padding=True, return_tensors="pt").to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logit = net(**enc)
            loss = lossf(logit.float(), y[i:j].to(logit.device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run = float(loss) if run is None else 0.98 * run + 0.02 * float(loss)
            if s % 1000 == 0:
                say(f"  rr epoch {ep} step {s:,}/{steps:,} loss {run:.4f} ({(time.time() - t0) / 60:.1f} min)")
            s += 1
            if time.time() - t0 > RR_MIN * 60:
                say(f"  rr: time budget reached at step {s:,}")
                stop = True
                break
        if stop:
            break
    (DIR / "rr").mkdir(parents=True, exist_ok=True)
    base.save_pretrained(DIR / "rr")
    tok.save_pretrained(DIR / "rr")
    say(f"rr_train done in {(time.time() - t0) / 60:.1f} min")


def _score(net, tok, dev, a, b, bs=512):
    import torch
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])
    out = np.empty(len(a), dtype=np.float32)
    amp = dev == "cuda"
    with torch.no_grad():
        for s in range(0, len(a), bs):
            idx = order[s:s + bs]
            enc = tok([a[k] for k in idx], [b[k] for k in idx], truncation=True, max_length=RR_MAXLEN,
                      padding=True, return_tensors="pt").to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logit = net(**enc)
            out[idx] = torch.sigmoid(logit.float()).cpu().numpy()
    return out


def rr_score():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t0 = time.time()
    dev = _device()
    _, Scorer = _modules()
    tok = AutoTokenizer.from_pretrained(DIR / "rr")
    net = _wrap(Scorer(AutoModelForSequenceClassification.from_pretrained(DIR / "rr", num_labels=1).to(dev)), dev)
    net.eval()
    # lockbox: real candidates + synthetic decoys at the test rate (test-like validation)
    lock = _sample_s1([-1])
    gold = _gold_pairs().join(lock.select("s1_id"), on="s1_id").with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    cand = _cands("train", lock).join(gold, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    real = _pair_text("train", cand.select("s1_id", "cand_id", "country", "src", "label"))
    syn = synthetic_decoys("train", lock, seed=99).select(real.columns)
    val = pl.concat([real, syn])
    val = val.with_columns(pl.Series("p", _score(net, tok, dev, val["ta"].to_list(), val["tb"].to_list())))
    val.drop("ta", "tb").write_parquet(DIR / "val_scores.parquet")
    say(f"  scored lockbox: {real.height:,} real pairs + {syn.height:,} synthetic decoys "
        f"(mean p: matches {val.filter(pl.col('label') == 1)['p'].mean():.3f}, "
        f"decoys {val.filter(pl.col('src') == 'syn')['p'].mean():.3f})")
    parts = []
    test_cands = _cands("test")
    for c in io.countries("test"):
        cd = _pair_text("test", test_cands.filter(pl.col("country") == c).select("s1_id", "cand_id", "country"))
        t1 = time.time()
        for sl in cd.iter_slices(4_000_000):      # India test is ~20M pairs: keep the Python strings bounded
            p = _score(net, tok, dev, sl["ta"].to_list(), sl["tb"].to_list())
            parts.append(sl.select("s1_id", "cand_id", "country").with_columns(pl.Series("p", p)))
        say(f"  scored test {c}: {cd.height:,} pairs in {(time.time() - t1) / 60:.1f} min ({cd.height / max(time.time() - t1, 1e-6):,.0f}/s)")
        del cd
    pl.concat(parts).write_parquet(DIR / "test_scores_raw.parquet")
    say(f"rr_score done in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- 4. decision + outputs
def decide_stage():
    from sklearn.isotonic import IsotonicRegression
    from .stack import RULES, f05, gold_counts, select
    t0 = time.time()
    val = pl.read_parquet(DIR / "val_scores.parquet").with_columns(pl.lit(1.0).alias("w"))
    half = (pl.col("s1_id").hash(seed=5) % 2)
    A, B = val.filter(half == 0), val.filter(half == 1)
    lock = _sample_s1([-1]).with_columns(half.alias("h"))
    ids_a = lock.filter(pl.col("h") == 0)["s1_id"].to_list()
    ids_b = lock.filter(pl.col("h") == 1)["s1_id"].to_list()
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(A["p"].to_numpy(), A["label"].to_numpy())
    cal = lambda df: df.with_columns(pl.Series("p", iso.predict(df["p"].to_numpy()).astype(np.float32)))
    A, B = cal(A), cal(B)
    gold_n = gold_counts()
    res = sorted(((*f05(select(A, cfg), ids_a, gold_n), cfg) for cfg in RULES), key=lambda r: (-r[0], -r[1]))
    for r in res[:5]:
        say(f"    half A: {r[0]:.5f} (with decoys)  {r[1]:.5f}  {r[2]}")
    cfg = res[0][2]
    real = lambda df: df.filter(pl.col("src") != "syn")
    say("  LOCKBOX half B with %s: test-like (synthetic decoys) %.5f | plain %.5f"
        % (cfg, f05(select(B, cfg), ids_b, gold_n)[1], f05(select(real(B), cfg), ids_b, gold_n)[1]))
    for c in sorted(lock["country"].unique().to_list()):
        ib = lock.filter((pl.col("h") == 1) & (pl.col("country") == c))["s1_id"].to_list()
        say("    %s: test-like %.5f | plain %.5f" % (c, f05(select(B.filter(pl.col("s1_id").is_in(ib)), cfg), ib, gold_n)[1],
                                                     f05(select(real(B).filter(pl.col("s1_id").is_in(ib)), cfg), ib, gold_n)[1]))
    te = cal(pl.read_parquet(DIR / "test_scores_raw.parquet"))
    te.filter(pl.col("p") >= 0.01).write_parquet(DIR / "rr_test_scores.parquet")
    matches = select(te.select("s1_id", "cand_id", "p"), cfg)
    out = C.OUT.parent / "output_rr"
    out.mkdir(parents=True, exist_ok=True)
    all_s1 = pl.read_parquet(io.raw_path("test", "s1"), columns=["entity_id"])["entity_id"].to_list()
    io.write_id_lists(all_s1, matches.select("s1_id", "cand_id"), "cand_id", out / "matching_results.tsv", "matched_entity_ids")
    io.write_id_lists(all_s1, te.select("s1_id", "cand_id"), "cand_id", out / "candidate_pairs.tsv", "candidate_entity_ids")
    say(f"  wrote {out}: {matches.height:,} matches over {te.height:,} candidate pairs")
    io.check_outputs(out)
    say(f"decide done in {(time.time() - t0) / 60:.1f} min")


STAGES = {"bi_train": bi_train, "bi_encode": bi_encode, "retrieve": retrieve, "rr_train": rr_train,
          "rr_score": rr_score, "decide": decide_stage}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python -m src.rerank {{{'|'.join(STAGES)}}}")
    io.ensure_dirs()
    DIR.mkdir(parents=True, exist_ok=True)
    t = time.time()
    STAGES[sys.argv[1]]()
    print(f"[rerank {sys.argv[1]}] done in {time.time() - t:.0f}s")
