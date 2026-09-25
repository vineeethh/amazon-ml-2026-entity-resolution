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
"""
import argparse
import time

import polars as pl
import pyarrow.parquet as pq

from . import block, decide, embed, features, mine, model, normalize
from . import config as C
from . import io_utils as io


def _countries(split, country):
    return [country] if country else io.countries(split)


def stage_tune():
    preds = pl.read_parquet(C.WORK / "model" / "train_preds.parquet")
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
    cfg, dev_score = decide.tune(pr, gold, ids["entity_id"].to_list())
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
    lp = C.WORK / "model" / "loco_preds.parquet"
    if lp.exists():
        loco = pl.read_parquet(lp)
        ids, gold, _ = rep["dev"]
        for c in sorted(loco["country"].unique().to_list()):
            cid = ids.filter(pl.col("country_key") == c)["entity_id"].to_list()
            pp = decide.apply(loco.filter(pl.col("country") == c).select("s1_id", "cand_id", "p"), cfg)
            print(f"  LOCO {c} (model never saw {c}): F0.5={decide.macro_f05(pp, gold.filter(pl.col('s1_id').is_in(cid)), cid):.5f}")


def stage_predict():
    cfg = decide.load_cfg()
    preds, cands = [], []
    for c in io.countries("test"):
        scored = []
        # batches keep RAM flat (India test is ~25M pairs); predictions are row-wise, so same values
        for batch in pq.ParquetFile(io.feat_path("test", c)).iter_batches(batch_size=2_000_000):
            f = pl.from_arrow(batch)
            scored.append(f.select("s1_id", "cand_id").with_columns(pl.Series("p", model.predict(f))))
        preds.append(pl.concat(scored))
        cands.append(pl.read_parquet(io.cand_path("all", "test", c), columns=["s1_id", "cand_id"]))
        print(f"  scored test {c}: {preds[-1].height:,} pairs")
    matches = decide.apply(pl.concat(preds), cfg)
    cand = pl.concat(cands)
    all_s1 = pl.read_parquet(io.raw_path("test", "s1"), columns=["entity_id"])["entity_id"].to_list()
    io.write_id_lists(all_s1, matches, "cand_id", C.OUT / "matching_results.tsv", "matched_entity_ids")
    io.write_id_lists(all_s1, cand, "cand_id", C.OUT / "candidate_pairs.tsv", "candidate_entity_ids")
    check_outputs()


def check_outputs():
    """Same rules as the organizers' validator (run theirs too)."""
    t1 = pl.read_parquet(io.raw_path("test", "s1"), columns=["entity_id", "country_key"])
    pool_ids = set(pl.concat([pl.read_parquet(io.raw_path("test", s), columns=["entity_id"])
                              for s in ("s2", "s3")])["entity_id"].to_list())
    rd = lambda p: pl.read_csv(p, separator="\t", infer_schema=False, quote_char=None).fill_null("")
    m, cnd = rd(C.OUT / "matching_results.tsv"), rd(C.OUT / "candidate_pairs.tsv")
    errs = []
    for name, df, col in [("matching", m, "matched_entity_ids"), ("candidates", cnd, "candidate_entity_ids")]:
        if df.height != t1.height or df["source1_entity_id"].n_unique() != df.height:
            errs.append(f"{name}: row count / duplicate S1 problem")
        if set(df["source1_entity_id"].to_list()) != set(t1["entity_id"].to_list()):
            errs.append(f"{name}: S1 ids differ from test_source1")
        for lst in df[col].to_list():
            ids = [x for x in lst.split(",") if x]
            if len(ids) != len(set(ids)) or any(not (x.startswith("S2-") or x.startswith("S3-")) for x in ids) \
                    or any(x not in pool_ids for x in ids):
                errs.append(f"{name}: bad id list {lst[:80]}")
                break
    cm = dict(zip(cnd["source1_entity_id"].to_list(), cnd["candidate_entity_ids"].to_list()))
    for s, lst in zip(m["source1_entity_id"].to_list(), m["matched_entity_ids"].to_list()):
        if lst and not set(lst.split(",")) <= set(cm.get(s, "").split(",")):
            errs.append(f"matched ids not in candidates for {s}")
            break
    n = m.with_columns(pl.col("matched_entity_ids").str.split(",").list.eval(
        pl.element().filter(pl.element() != "")).list.len().alias("k")).join(
        t1.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id")
    print("  predicted matches per S1 by country:")
    print(n.group_by("country_key").agg(pl.col("k").mean().round(2).alias("mean_k"),
                                        (pl.col("k") == 0).mean().round(4).alias("share_empty")).sort("country_key"))
    print("  CHECKS:", "PASS" if not errs else "FAIL -> " + "; ".join(errs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--split", choices=["train", "test"], default=None)
    ap.add_argument("--country", default=None)
    ap.add_argument("--loco", action="store_true")
    ap.add_argument("--no-emb", action="store_true")
    a = ap.parse_args()
    io.ensure_dirs()
    t0 = time.time()
    splits = [a.split] if a.split else ["train", "test"]
    s = a.stage
    if s in ("prepare", "all"):
        io.convert_all()
        io.make_sample()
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
        model.train(loco=a.loco or s == "all")
    if s in ("tune", "all"):
        stage_tune()
    if s in ("predict", "all"):
        stage_predict()
    if s == "check":
        check_outputs()
    print(f"[{s}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
