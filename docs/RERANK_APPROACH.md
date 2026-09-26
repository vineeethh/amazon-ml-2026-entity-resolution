# Alternative approach: neural retrieve-and-rerank

A second, independent matcher, to run on another Kaggle account while the GBDT pipeline
(round 3: `er/src/stack.py`, `scripts/kaggle_round3.sh`) runs on the first. It uses no hand-made
similarity features: two fine-tuned transformers do the matching.

Code: `er/src/rerank.py` · Kaggle job: `scripts/kaggle_rerank.sh` · push: `scripts/push_rerank_job.sh`

## Why

| | |
|---|---|
| Leaderboard so far (GBDT pipeline) | first submission 0.893, v1 0.910, **v2 0.941**; train lockbox ~0.975 |
| Cause of the gap | the test pools hold ~1.1 more S2/S3 records per S1 than train, mostly **decoys**: a near-copy of the business with the house number shifted **up** by a small amount (2313 → 2314), or one name word changed/added ("SRI Services" → "SRI Spices", "Sam Trading" → "Sam Trading Exports") |
| Checked | no leakage (record IDs carry no signal, files are shuffled); decoys do not come in groups, so they must be recognized pair by pair |
| Idea | a cross-encoder reads both records together and learns which small differences are noise (typos, transliteration, abbreviations) and which mean another business ([Ditto](https://arxiv.org/abs/2004.00584); cross-encoders beat bi-encoders for matching: [arXiv 2607.24688](https://arxiv.org/abs/2607.24688)) |

## Stages (`python -m src.rerank <stage>`, after `src.run prepare` and `normalize` for both splits)

| Stage | What it does | GPU | Time on Kaggle T4 x2 (estimate) |
|---|---|---|---|
| `bi_train` | fine-tune `intfloat/multilingual-e5-small` (MIT, 118M) on train pairs (S1 text → text of a true copy), in-batch negatives, both directions | yes | ~15-45 min |
| `bi_encode` | embed all S1 and pool records (train sample + test) | yes | ~20 min |
| `retrieve` | candidates: top 6 per source + reverse top 2, at most 14 per S1; prints candidate recall on train | yes | ~20 min |
| `rr_train` | fine-tune `FacebookAI/xlm-roberta-base` (MIT, 278M) as a cross-encoder on real matches, the hardest retrieved non-matches, and **synthetic decoys at the test rate** (~0.9 per S1: a true copy with house number +1..25 and/or one name word changed/added) | yes | ~60-75 min (budget) |
| `rr_score` | score the lockbox (+ synthetic decoys = **test-like validation**) and every test candidate (~23M pairs) | yes | ~1.5-2 h |
| `decide` | isotonic calibration + decision rule chosen on half of the lockbox, reported on the other half; one S1 per record; writes `output_rr/` and `work/rr/rr_test_scores.parquet` | CPU | ~10-15 min |

Whole Kaggle run including setup and prepare: **~5-6 h** (Kaggle limit 12 h).

Record text: `name_norm | addr_norm` from `normalize.py` (transliterated, abbreviations mapped).
Decision rules and the F0.5 metric are shared with `stack.py` (`RULES`, `select`, `f05`).

## Outputs (`/kaggle/working` of the notebook)

| File | Use |
|---|---|
| `rr_matching_results.tsv.gz` | the submission file (passed the organizers' validator with `--check-ids`) |
| `rr_candidate_pairs.tsv.gz` | the pairs the cross-encoder scored (for the final zip, if this variant is chosen) |
| `rr_test_scores.parquet` | calibrated pair probabilities >= 0.01, to average with the round-3 model later |
| `report.txt` | candidate recall, training loss, lockbox half-B score **with synthetic decoys (test-like)** and without |
| `status.txt`, `logs/` | one line per stage; full logs |

## Knobs (set as environment variables when running `push_rerank_job.sh`; they are passed into the kernel)

| Variable | Default | Change when |
|---|---|---|
| `ER_RR_BATCH` | 64 | CUDA out of memory in `rr_train` → 32 |
| `ER_BI_BATCH` | 256 | CUDA out of memory in `bi_train` → 128 |
| `ER_RR_MIN` / `ER_BI_MIN` | 75 / 45 | training time budgets in minutes (training stops early, the model is still saved) |
| `ER_RR_POS` / `ER_RR_NEG` | 500000 / 600000 | cross-encoder training pairs (fewer = faster) |
| `ER_RR_CAP` | 14 | candidates per S1 scored by the cross-encoder (fewer = faster scoring, lower recall) |
| `ER_RR_K_FWD` / `ER_RR_K_REV` | 6 / 2 | retrieval depth |
| `ER_DECOY_RATE` | 0.9 | synthetic decoys per S1 in training and validation |
| `ER_RR_MODEL` | FacebookAI/xlm-roberta-base | e.g. `Alibaba-NLP/gte-multilingual-reranker-base` (Apache-2.0) - check the license first |
| `ER_BI_MODEL` | intfloat/multilingual-e5-small | e.g. `intfloat/multilingual-e5-base` (MIT, slower) |

All models used must stay MIT or Apache-2.0 and at most 8B parameters (organizers' rule).

## Tested

Smoke-tested end to end on a small slice (12k train S1, 6k test S1) with tiny stand-in transformers:
every stage runs, outputs pass the organizers' validator. The real models run for the first time on Kaggle.
