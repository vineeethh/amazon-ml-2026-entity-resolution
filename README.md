# Business Entity Resolution — pipeline

> **Run guide: [er/README.md](er/README.md)** (local Apple Silicon Mac, step by step, with the first
> run's results in §8). Where the run stands and how to finish it: [continuation.md](continuation.md).
> This file describes the earlier Kaggle-notebook setup.

One pipeline, CPU and GPU steps together. Run it on a Kaggle GPU notebook (or any machine
with a GPU); the GPU is used only in the `embed` step, everything else runs on the CPU cores.

## How it solves the problem

Every S2/S3 record is either a noisy copy of exactly one S1 business or a distractor
(EDA: 0 exclusivity violations, 100% same-country pairs). So for each record we find the S1 it
came from (or none), then group by S1.

```text
prepare   TSV -> parquet; shared training sample + folds + lockbox
mine      learn token maps from train pairs (ltd/limited, mh/maharashtra, praivet->private ...)
normalize cleaned views of every record + blocking keys (transliteration, legal forms, numbers)
block     CPU shortlist: shared rare keys, both directions (S1->S2/S3 and S2/S3->S1)
embed     GPU shortlist: multilingual embeddings, both directions (+ cosine feature)
features  union of shortlists (= candidate_pairs) + ~40 pair features
train     LightGBM, out-of-fold predictions, lockbox, calibration, leave-one-country-out
tune      choose the decision rule (thresholds or expected-F0.5) on out-of-fold predictions
predict   test -> output/matching_results.tsv + candidate_pairs.tsv + checks
```

## File structure

```text
er/
├── src/
│   ├── config.py      settings (paths, sample size, top-K, model) - override with ER_* env vars
│   ├── io_utils.py    TSV -> parquet, training sample/folds, output writers
│   ├── normalize.py   cleaning rules, blocking keys, normalize stage
│   ├── mine.py        token maps mined from train pairs
│   ├── block.py       CPU blocking + recall report
│   ├── embed.py       GPU embeddings: encode, top-k, pair cosine
│   ├── features.py    candidate union + pair features
│   ├── model.py       LightGBM OOF / lockbox / calibration / LOCO
│   ├── decide.py      exclusivity, selection rules, macro-F0.5, tuning
│   └── run.py         command-line entry point for every stage
├── pipeline.ipynb     the same steps as notebook cells (Kaggle-ready)
├── requirements.txt
└── README.md
work/                  intermediate files (created)      output/   final TSVs (created)
```

## 1. Get the data and code onto Kaggle (once)

1. Zip your `dataset/` folder (train/ and test/ with the TSVs). Kaggle → **Datasets → New Dataset**
   → upload the zip → keep it **Private**. Upload the code zip (`er_code.zip`) the same way,
   or as a second file in the same dataset.
2. New notebook → **Add Input** → your dataset. Settings: **Accelerator = GPU T4 x2** (or P100),
   **Internet = On** (needed to download the embedding model and pip packages).
3. Disk: `/kaggle/working` keeps only a limited amount of output between sessions. Put
   `ER_WORK` on the larger temporary disk (check free space with `!df -h`) and copy only
   what you need to keep (the two TSVs, `work/model/`, `work/maps.json`) to `/kaggle/working`.
4. Interactive sessions lose their files when they stop. For long runs use
   **Save Version → Save & Run All**; its output can be attached as input to the next notebook.

## 2. Run order and what to check after each step

Set the environment once (paths are examples; see `pipeline.ipynb`):
`ER_DATA=/kaggle/input/<your-dataset>/dataset  ER_WORK=/tmp/work  ER_OUT=/kaggle/working/output`

| # | Command | Check before moving on |
|---|---|---|
| 1 | `python -m src.run prepare` | Row counts match the EDA report; sample size printed |
| 2 | `python -m src.run mine` | Examples look right: state → abbreviation, transliteration → Latin word. No two unrelated words merged |
| 3 | `python -m src.run normalize --split train` then `--split test` | A few rows of `work/norm/*.parquet` look clean (native script transliterated, legal forms gone from `name_core`) |
| 4 | `python -m src.run block --split train` | Pairs per S1 printed. Then `python -m src.run recall`: **blk recall** per country |
| 5 | `python -m src.run embed --split train` (GPU) | Encoding speed printed (texts/s). Recall again: **all** should beat **blk** |
| 6 | `python -m src.run features --split train` | Pairs and columns printed per country |
| 7 | `python -m src.run train --loco` | Fold iterations, top features, LOCO lines |
| 8 | `python -m src.run tune` | Dev OOF score, **LOCKBOX score**, per-country score vs blocking ceiling, LOCO scores |
| 9 | `block`, `embed`, `features` with `--split test` | Same sanity lines for france / india / us |
| 10 | `python -m src.run predict` | `CHECKS: PASS`, predicted matches per S1 by country (France should look similar to the others) |
| 11 | Organizers' validator on `output/` | PASS → submission gate → upload `matching_results.tsv` |

Run a single country with `--country france` to time things on the smallest one first.

## 3. Knobs (environment variables or `config.py`)

| Setting | Default | When to change |
|---|---|---|
| `ER_TRAIN_FRAC` | 0.15 | Lower (0.05–0.08) for a fast first pass; higher for the final model if time allows |
| `ER_TOPK_FWD` | 8 | Raise if blocking recall is below ~0.98; lower if features/training are too slow |
| `ER_MAX_DF` | 400 | Raise if recall is low on chain-heavy names; lower if blocking is slow or runs out of RAM |
| `ER_MIN_SWAP` | 30 | Raise if `mine` merges unrelated words |
| `ER_EMB_MODEL` | intfloat/multilingual-e5-small | Any MIT/Apache-2.0 model ≤8B; **verify the license on its model card** |
| `ER_EMB_BATCH` | 512 | Lower on out-of-memory errors |
| `ER_JOBS` | all cores | Lower if RAM runs out during `normalize` |
| `BLOCK_CHUNK` (config.py) | 20000 | Lower if RAM runs out during `block` |

Skip the GPU step entirely with `python -m src.run all --no-emb` (the model then trains without `emb_cos`).
Important: train and test must use the same setup — if test has embeddings, train must too.

## 4. What was tested

The code was run end to end on a synthetic mock dataset in the PS format (same noise types as
the EDA: native-script names, website names, chains, state swaps, legal-form swaps, France),
including a 40k-S1 / 176k-record test split, with a hashing encoder in place of the GPU model
(`ER_FAKE_EMB=1`). The embedding model itself could not be downloaded in that environment, so
the first real `embed` run is the first time the real model runs — start with `--country france`.
Mock scores say nothing about real performance; only the lockbox and LOCO numbers on the real
train sample do.

## 5. Final package

Copy `src/`, `README.md`, `requirements.txt` into `code/business_entity_resolution/`, both TSVs
into `output/`, and add the filled `Documentation_template.md`. Before that, pin exact versions
with `pip freeze | grep -iE "polars|rapidfuzz|anyascii|lightgbm|scikit-learn|pyarrow|pandas|numpy|sentence-transformers|torch"`.
