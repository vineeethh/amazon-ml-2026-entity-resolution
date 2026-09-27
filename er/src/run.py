"""Pipeline entry point. Run from the project folder:  python -m src.run <stage> [options]

Stages (in order):
  prepare    TSV -> parquet, shared train sample + folds + lockbox
  mine       mine token maps (abbreviations, states, transliterations) from train pairs
  normalize  cleaned views + blocking keys          (--split train|test)
  block      CPU rare-key blocking                  (--split, --country)
  embed      GPU embeddings + extra candidates      (--split, --country)   [optional]
  recall     blocking recall on the train sample
  features   candidate union + pair features        (--split, --country)
  train      LightGBM OOF + lockbox + calibration   (--loco for leave-one-country-out)
  tune       choose the decision rule on OOF, report lockbox / LOCO / segments
  predict    test -> output/matching_results.tsv + candidate_pairs.tsv, with checks
  all        everything above (--no-emb to skip the GPU stage)
  shift      train-vs-test classifier for the test decoys (after features; see shift.py)
  s1         round 3 stage 1: XGBoost (GPU) with decoy weights -> output_s1   (see stack.py)
  ce_train   round 3 cross-encoder fine-tuning on train folds 0-1              (see ce.py)
  ce_score   cross-encoder scores for uncertain pairs (train folds 2-4, lockbox, test)
  s2         round 3 stage 2 (group features + ce) + no-match model + France self-training
             -> output_s2, output_s2fr   (--no-selftrain to skip France self-training)

Decoy fix: `train --shift` (test-like weights on non-matches), `tune --fix-rule` (keep the model
folder's decision.json, report only), `predict --shift` (old model: p / d(x)). ER_MODEL_DIR picks
the model folder (default work/model), ER_OUT the output folder.
"""
import argparse
import time

import polars as pl
import pyarrow.parquet as pq

from . import block, ce, decide, decoys, embed, features, mine, model, normalize, shift, stack
from . import config as C
from . import io_utils as io


def _countries(split, country):
    return [country] if country else io.countries(split)


def stage_tune(fix_rule=False):
    preds = pl.read_parquet(C.MODEL_DIR / "train_preds.parquet")
    gt = pl.read_parquet(io.gt_pairs_path())
    s1 = io.load_sample().filter(pl.col("role") == "s1")
    rep = {}
    for name, cond in [("dev", pl.col("fold") >= 0), ("lockbox", pl.col("fold") == -1)]:
        ids = s1.filter(cond)
        gold = gt.join(ids.select(pl.col("entity_id").alias("s1_id")), on="s1_id", how="semi")
        pr = preds.filter(cond).select("s1_id", "cand_id", "p", "country")
        rep[name] = (ids, gold, pr)
    ids, gold, pr = rep["dev"]
    print("  tuning on out-of-fold predictions (dev folds):")
    best, best_score = decide.tune(pr, gold, ids["entity_id"].to_list())
    if fix_rule:     # train-distribution tuning would undo the decoy correction: keep the rule
        cfg = decide.load_cfg()
        dev_score = decide.macro_f05(decide.apply(pr, cfg), gold, ids["entity_id"].to_list())
        print(f"  rule kept: {cfg}   dev OOF macro-F0.5 = {dev_score:.5f}  (tuning alone would pick {best})")
    else:
        cfg, dev_score = best, best_score
        decide.save_cfg(cfg)
        print(f"  chosen rule: {cfg}   dev OOF macro-F0.5 = {dev_score:.5f}")
    ids, gold, pr = rep["lockbox"]
    lock_pred = decide.apply(pr, cfg)
    print(f"  LOCKBOX macro-F0.5 = {decide.macro_f05(lock_pred, gold, ids['entity_id'].to_list()):.5f}")
    for c in sorted(ids["country_key"].unique().to_list()):
        cid = ids.filter(pl.col("country_key") == c)["entity_id"].to_list()
        g = gold.filter(pl.col("s1_id").is_in(cid))
        pp = lock_pred.filter(pl.col("s1_id").is_in(cid))
        ceiling = g.join(pr, on=["s1_id", "cand_id"], how="semi")
        print(f"    {c}: F0.5={decide.macro_f05(pp, g, cid):.5f}  "
              f"(blocking ceiling {decide.macro_f05(ceiling, g, cid):.5f})")
    lp = C.MODEL_DIR / "loco_preds.parquet"
    if lp.exists():
        loco = pl.read_parquet(lp)
        ids, gold, _ = rep["dev"]
        for c in sorted(loco["country"].unique().to_list()):
            cid = ids.filter(pl.col("country_key") == c)["entity_id"].to_list()
            pp = decide.apply(loco.filter(pl.col("country") == c).select("s1_id", "cand_id", "p"), cfg)
            print(f"  LOCO {c} (model never saw {c}): F0.5={decide.macro_f05(pp, gold.filter(pl.col('s1_id').is_in(cid)), cid):.5f}")


def score_test(with_d):
    """p (model in C.MODEL_DIR) and, if asked, the decoy ratio d for every test pair. Cached in the
    model folder, so a second output from the same model (with / without --shift) does not rescore."""
    cache = C.MODEL_DIR / "test_scores.parquet"
    if cache.exists():
        sc = pl.read_parquet(cache)
        if not with_d or "d" in sc.columns:
            print(f"  test scores from {cache}")
            return sc
    parts = []
    for c in io.countries("test"):
        scored = []
        # batches keep RAM flat (India test is ~25M pairs); predictions are row-wise, so same values
        for batch in pq.ParquetFile(io.feat_path("test", c)).iter_batches(batch_size=2_000_000):
            f = pl.from_arrow(batch)
            cols = [pl.Series("p", model.predict(f))]
            if with_d:
                cols.append(pl.Series("d", shift.ratio(f)))
            scored.append(f.select("s1_id", "cand_id").with_columns(cols).with_columns(pl.lit(c).alias("country")))
        parts.append(pl.concat(scored))
        print(f"  scored test {c}: {parts[-1].height:,} pairs")
    sc = pl.concat(parts)
    sc.write_parquet(cache)
    return sc


def stage_predict(use_shift=False):
    cfg = decide.load_cfg()
    sc = score_test(use_shift)
    if use_shift:
        sc = sc.with_columns((pl.col("p") / pl.col("d")).alias("p"))
        print("  decoy correction: p / d;  pairs with p >= 0.6 before -> after, by country:")
        print(sc.group_by("country").agg((pl.col("p") * pl.col("d") >= 0.6).sum().alias("before"),
                                         (pl.col("p") >= 0.6).sum().alias("after")).sort("country"))
    cands = [pl.read_parquet(io.cand_path("all", "test", c), columns=["s1_id", "cand_id"])
             for c in io.countries("test")]
    matches = decide.apply(sc.select("s1_id", "cand_id", "p"), cfg)
    cand = pl.concat(cands)
    all_s1 = pl.read_parquet(io.raw_path("test", "s1"), columns=["entity_id"])["entity_id"].to_list()
    io.write_id_lists(all_s1, matches, "cand_id", C.OUT / "matching_results.tsv", "matched_entity_ids")
    io.write_id_lists(all_s1, cand, "cand_id", C.OUT / "candidate_pairs.tsv", "candidate_entity_ids")
    check_outputs()


def check_outputs():
    io.check_outputs(C.OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--split", choices=["train", "test"], default=None)
    ap.add_argument("--country", default=None)
    ap.add_argument("--loco", action="store_true")
    ap.add_argument("--no-emb", action="store_true")
    ap.add_argument("--shift", action="store_true", help="decoy fix: train weights / predict p / d")
    ap.add_argument("--fix-rule", action="store_true", help="tune: keep decision.json, report only")
    ap.add_argument("--no-selftrain", action="store_true", help="s2: skip the France self-training variant")
    a = ap.parse_args()
    io.ensure_dirs()
    t0 = time.time()
    splits = [a.split] if a.split else ["train", "test"]
    s = a.stage
    if s in ("prepare", "all"):
        io.convert_all()
        io.make_sample()
        decoys.make()
    if s in ("mine", "all"):
        mine.mine()
    if s in ("normalize", "all"):
        for sp in splits:
            normalize.normalize_split(sp)
    if s in ("block", "all"):
        for sp in splits:
            for c in _countries(sp, a.country):
                block.block_country(sp, c)
    if s == "embed" or (s == "all" and not a.no_emb):
        for sp in splits:
            for c in _countries(sp, a.country):
                embed.encode_country(sp, c)
                embed.emb_candidates(sp, c)
    if s in ("features", "all"):
        for sp in splits:
            for c in _countries(sp, a.country):
                features.build(sp, c)
    if s in ("recall", "all"):
        block.recall_report("train")
    if s in ("train", "all"):
        model.train(loco=a.loco or s == "all", use_shift=a.shift)
    if s in ("tune", "all"):
        stage_tune(fix_rule=a.fix_rule)
    if s in ("predict", "all"):
        stage_predict(use_shift=a.shift)
    if s == "shift":
        shift.fit()
    if s == "s1":
        stack.stage1()
    if s == "ce_train":
        ce.train()
    if s == "ce_score":
        ce.score()
    if s == "s2":
        stack.stage2(selftrain=not a.no_selftrain)
    if s == "check":
        check_outputs()
    print(f"[{s}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
