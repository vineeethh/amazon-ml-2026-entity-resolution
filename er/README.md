# Business Entity Resolution: run guide (Apple Silicon Mac, fully local)

This file is the single source of truth for running the project. It is written so that a person
or a coding agent can run it end to end on a MacBook (M-series) with no GPU
cloud. Follow the sections in order. Do not change anything under `src/` unless a step below
tells you to or the owner asks.

## 0. What the pipeline does (read once)

Every S2/S3 record is either a noisy copy of exactly one S1 business or a distractor
(EDA: 0 exclusivity violations, 100% same-country pairs). For each record we find the S1 it
came from (or none), then group by S1. Metric: macro F0.5 over S1 records.

```text
prepare    TSV -> parquet; one shared training sample (15% of train S1 + their matches) + folds + lockbox
mine       learn token maps from train pairs (limited->ltd, praivet->pvt, saauth->south ...)
normalize  cleaned "views" of every record + blocking keys + embedding text   (CPU, ~1-2 min)
block      CPU shortlist: shared rare keys, both directions (S1->S2/S3 and S2/S3->S1)
embed      Apple-GPU shortlist: multilingual-e5-small embeddings, both directions (+ emb_cos)
features   union of shortlists (= candidate_pairs) + ~40 pair features
train      LightGBM out-of-fold, lockbox, isotonic calibration, leave-one-country-out (LOCO)
tune       choose the decision rule on out-of-fold predictions; print lockbox + LOCO scores
predict    test -> output/matching_results.tsv + output/candidate_pairs.tsv + checks
```

Countries: train has `india` and `us`; test has `france`, `india`, `us`. France never appears in
train. LOCO (train on one country, score the other) is the stand-in for how we will do on France.

## 1. Folder layout

```text
<repo>/                         <- this repository (was the shared Amazon_ML/ folder)
├── dataset/train/*.tsv         train_source1/2/3.tsv, train_ground_truth.tsv  (NOT in git: copy in)
├── dataset/test/*.tsv          test_source1/2/3.tsv                           (NOT in git: copy in)
├── utils/validate_submission.py  organizers' validator
├── pipeline.ipynb              OLD Kaggle copy - ignore it
└── er/                         <- run everything from here
    ├── src/                    config, io_utils, normalize, mine, block, embed, features, model, decide, run
    ├── pipeline.ipynb          same steps as notebook cells (optional; the CLI below is preferred)
    ├── requirements.txt        pinned versions
    ├── work/                   intermediate files (created, can reach ~25 GB)
    └── output/                 final TSVs (created)
```

Expected input rows (without the header): train S1 2,206,821 / S2 5,034,616 / S3 5,285,603 /
ground truth 2,206,821; test S1 1,732,544 / S2 4,887,273 / S3 5,082,316.

## 2. One-time setup

```bash
cd <repo>/er                           # <repo> = your clone of this repository
sysctl -n hw.memsize | awk '{print $1/1024^3 " GB RAM"}'; sysctl -n hw.ncpu; df -h .
python3 --version                      # needs 3.11 - 3.14; macOS may ship an older python3
python3 -m venv .venv                  # if too old: brew install python@3.13 && python3.13 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'Apple GPU (mps):', torch.backends.mps.is_available())"
mkdir -p logs
```

`mps` must print `True`; otherwise the embedding step falls back to CPU and becomes very slow.
Free disk needed: ~30 GB. The first `embed` run downloads the model
`intfloat/multilingual-e5-small` (~470 MB, MIT license) from Hugging Face, so internet is needed once.

Every new terminal needs this before any command:

```bash
cd <repo>/er && source .env.sh
```

`.env.sh` activates `.venv` and exports `ER_DATA=../dataset ER_WORK=work ER_OUT=output
PYTHONUNBUFFERED=1 ER_EMB_SCORE_GB=1 ER_MIN_SWAP=60`, the settings of the first full run (§8).
Keep them so everyone builds the same token maps and embeddings.

Set the memory knobs **once**, from the RAM printed above:

| RAM | exports |
|---|---|
| 16 GB | `export ER_EMB_SCORE_GB=1` and run block/features for the test split one country at a time (§3). If block still runs out of memory, set `BLOCK_CHUNK = 10000` in `src/config.py` |
| 24 GB+ | defaults are fine (`ER_EMB_SCORE_GB=1.5`); `export ER_EMB_SCORE_GB=3` is a little faster |

Long runs: keep the Mac on power and prefix commands with `caffeinate -dims` so it does not
sleep. Close heavy apps during `embed` (the GPU and CPU share the same memory).

## 3. Run order and what to check after each step

Run each step from `er/`, logging to `logs/`. After each step compare the printed lines with the
"check" column. If a check fails, **stop and report**; do not tune things silently.

| # | Command | Check before moving on |
|---|---|---|
| 1 | `python -m src.run prepare 2>&1 \| tee logs/01_prepare.log` | Row counts equal §1. Sample line: S1 ≈ 331k (15% of 2.2M), lockbox ≈ 15% of that |
| 2 | `python -m src.run mine 2>&1 \| tee logs/02_mine.log` | "mined N mappings" with sensible examples: abbreviations (`limited`→`ltd`, state → code), transliterations (`praivet`→`pvt`). No two unrelated words merged (at 30, `creative`/`frontier` → `center` were; hence the default 60); if they are, raise `ER_MIN_SWAP` and rerun |
| 3 | `python -m src.run normalize --split train 2>&1 \| tee logs/03_norm_train.log`<br>`python -m src.run normalize --split test 2>&1 \| tee logs/03_norm_test.log` | Per-country row counts printed. Spot check (below): native-script names are Latin, `name_core` has no legal forms |
| 4 | `python -m src.run block --split train 2>&1 \| tee logs/04_block_train.log`<br>`python -m src.run recall 2>&1 \| tee logs/04_recall.log` | Pairs per S1 ≈ 15-30. **blk recall ≥ 0.97** per country. If lower, `export ER_TOPK_FWD=12` and rerun block |
| 5 | `caffeinate -dims python -m src.run embed --split train 2>&1 \| tee logs/05_embed_train.log`<br>`python -m src.run recall 2>&1 \| tee logs/05_recall.log` | `embedding model ... on mps`, texts/s ≥ 4,000. `emb` recall lines now appear next to `blk` |
| 6 | `python -m src.run features --split train 2>&1 \| tee logs/06_feat_train.log`<br>`python -m src.run recall 2>&1 \| tee logs/06_recall.log` | Pairs and ~45 columns per country. **`all` recall > `blk` recall** for each country (`all` = the union the model scores) |
| 7 | `python -m src.run train --loco 2>&1 \| tee logs/07_train.log` | 5 fold lines, top features, 2 LOCO lines |
| 8 | `python -m src.run tune 2>&1 \| tee logs/08_tune.log` | Dev OOF score, **LOCKBOX macro-F0.5**, per-country score vs blocking ceiling, LOCO scores. Write these numbers down (§5) |
| 9 | Test, **one country at a time**:<br>`for c in france us india; do python -m src.run block --split test --country $c; done 2>&1 \| tee logs/09_block_test.log` | Pairs per S1 similar to train. France should not be far off the others |
| 10 | `caffeinate -dims python -m src.run embed --split test 2>&1 \| tee logs/10_embed_test.log` | 3 countries encoded; no `GPU top-k disagrees` error |
| 11 | `for c in france us india; do python -m src.run features --split test --country $c; done 2>&1 \| tee logs/11_feat_test.log` | Pairs and columns per country |
| 12 | `python -m src.run predict 2>&1 \| tee logs/12_predict.log` | `CHECKS: PASS`. Mean predicted matches per S1 by country; France should look like the others |
| 13 | `python ../utils/validate_submission.py -m output/matching_results.tsv -c output/candidate_pairs.tsv -t ../dataset/test --check-ids` | PASS |

Spot check for step 3 (paste into `python`):

```python
import polars as pl
pl.Config.set_fmt_str_lengths(60)
d = pl.read_parquet("work/norm/train_pool_india.parquet")
print(d.filter(pl.col("is_native")).select("name_norm", "name_core", "name_key", "addr_core", "addr_nums").head(10))
print(d.filter(pl.col("is_domain")).select("name_norm", "name_core").head(5))
```

Time guide. Measured on an M5 (non-Pro, 16 GB) on this data: normalize ≈ 1-2 min in total;
embedding ≈ 4,400 texts/s (train ≈ 7 min, test 11.7M texts ≈ 45 min); embedding search
≈ 1 min train, ≈ 20 min test. An M5 Pro should be faster. Block, features and training were not
timed on a Mac; expect tens of minutes each for the test split. The whole first pass is roughly
3-4 hours. Run `--country france` first for any heavy step to get a quick timing.

## 4. Rules that avoid silent mistakes

- **Stages that skip existing outputs:** `prepare` (parquet files and `work/sample/sample.parquet`)
  and the encoding part of `embed` (`work/emb/*.npy`). Everything else overwrites.
- **Changed `src/normalize.py`, `src/mine.py`, `maps.json` or the embedding model?** Then rerun
  `normalize`, delete `work/emb/`, and rerun block → embed → features for **both** splits,
  then train → tune → predict. Old embeddings would silently not match the new text.
- **Changed `ER_TRAIN_FRAC`?** Delete `work/sample/`, `work/norm/train_*`, `work/cand/*_train_*`,
  `work/emb/train_*`, `work/feat/train_*` and `work/model/`, then restart from step 1.
- **Train and test must be built the same way.** Both splits go through `embed`, or neither does
  (`--no-emb` for both). A model trained with `emb_cos` cannot score a test set without it.
- `embed` checks the Apple GPU's top-k against the CPU for a few queries. If it raises
  `GPU top-k disagrees with CPU`, report it. `export ER_EMB_DEVICE=cpu` is a correct but much
  slower fallback (hours for test).
- Never tune thresholds or features on the lockbox. Tuning uses out-of-fold predictions only;
  the lockbox is the honest go/no-go number.

## 5. What to report back after a run

1. `recall` lines from step 6 (blk, emb and all, per country)
2. From `tune`: chosen rule, dev OOF score, LOCKBOX score, per-country lockbox scores vs ceiling,
   LOCO scores
3. From `predict`: `CHECKS` line and the per-country predicted-matches table
4. Validator result, plus wall-clock time per step (from the `[stage] done in Ns` lines)

## 6. Knobs (environment variables or `src/config.py`)

| Setting | Default | When to change |
|---|---|---|
| `ER_TRAIN_FRAC` | 0.15 | 0.08 for a fast first pass; higher only if time allows (see §4 before changing) |
| `ER_TOPK_FWD` | 8 | Raise if blk recall < 0.97; lower if features/training are too slow |
| `ER_MAX_DF` | 400 | Raise if recall is low on chain-heavy names; lower if block is slow or runs out of RAM |
| `ER_MIN_SWAP` | 60 | Raise if `mine` merges unrelated words |
| `ER_EMB_MODEL` | intfloat/multilingual-e5-small | Any MIT/Apache-2.0 model ≤ 8B; verify the license on its model card |
| `ER_EMB_BATCH` | 512 | Lower on out-of-memory during encoding |
| `ER_EMB_DEVICE` | auto | auto = cuda > mps > cpu |
| `ER_EMB_SCORE_GB` | 1.5 | Memory of one search block; lower on out-of-memory in `embed` |
| `ER_JOBS` | all cores | Threads for LightGBM and prediction |
| `BLOCK_CHUNK` (config.py) | 20000 | Lower if RAM runs out during `block` |
| `ER_FEAT_CHUNK` | 1000000 | Pairs per `features` slice; lower if RAM runs out during `features` (values do not change) |

`python -m src.run all` runs every stage in one go (add `--no-emb` to skip embeddings for both
splits). Prefer the step-by-step table for the first run so each check is seen.

## 7. Final package

Copy `src/`, `README.md` and `requirements.txt` into `code/business_entity_resolution/`, both
TSVs from `output/` into `output/`, and add the filled `Documentation_template.md`.

## 8. First full local run (M4, 10 cores, 16 GB) - results, changes, resuming

**Status (2026-09-25):** steps 1-9 done; step 10 (embed test) not finished yet.

Gates so far:

| Gate | Result |
|---|---|
| Recall, step 6 (blk / emb / **all**) | India 0.8967 / 0.9599 / **0.9757**; US 0.9318 / 0.9866 / **0.9922** |
| Tune, step 8 | rule `thr t1=0.6 t2=0.7`; dev OOF 0.9773; **LOCKBOX 0.9770** (India 0.9711 vs ceiling 0.9917; US 0.9809 vs 0.9977) |
| LOCO, step 8 | India 0.9527, US 0.9738 (expect France roughly 0.95-0.97) |

Blocking alone stays below 0.97 (misses are generic names such as `shree engineering pvt ltd`
and empty addresses); the embedding shortlist recovers them, so `all` passes. Raising
`ER_TOPK_FWD`/`ER_MAX_DF` barely helped and does not fit 16 GB on test.

Changes made during this run (all verified; see the notes in the code):
- `ER_MIN_SWAP` default 30 -> 60: at 30, `mine` mapped `creative` and `frontier` to `center`.
- `src/model.py`: `lightgbm` is imported inside functions. Loaded next to torch (two different
  `libomp` copies on macOS) it made the `embed` search segfault (exit 139, no traceback).
- `src/features.py`, `src/embed.py` (`pair_cos`), `src/run.py` (`predict`): built/scored in
  slices so India test fits 16 GB. Checked on train India: identical columns, types and values
  (ordinal ranks only permute within ties); batched predictions identical.

Measured times on this Mac (an M5 or M5 Pro is faster, especially `embed`):

| Step | Time | Peak RAM |
|---|---|---|
| prepare / mine / normalize (both splits) | 33 s / 19 s / 100 s | |
| block train / embed train / features train | 15 s / 11 min / 61 s | 3.4 / - / 13.7 GB (before slicing) |
| train `--loco` / tune | 24 min / 76 s | 6.5 GB |
| block test (france, us, india) | 9 s, 32 s, 45 s | India 19 GB (swaps, finishes) |
| embed test (projected) | encode ~101 min + search ~107 min | ~10 GB |

### Resuming on another machine at step 10

git does not carry `work/` (GBs, derived from the competition data). Either run from step 1
(~40 min here before step 10), or copy these files from the machine that ran steps 1-9 into the
same paths under `er/` (~3 GB; share privately, never via git), with the same commit and `.env.sh`:

```text
work/norm/test_*                    step 10-11 inputs (cleaned text, keys, name frequencies)
work/cand/blk_test_*                step 9 output
work/raw/test_*.parquet             ids, country list, final checks
work/model/lgb.txt iso.pkl meta.json decision.json    trained model + decision rule
work/emb/test_*.npy                 optional: finished encodings are reused, not redone
```

Then start at step 10. Do not rerun steps 1-9 there: new normalize output would no longer match
the copied blocking candidates and model.
