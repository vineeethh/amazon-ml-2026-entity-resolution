# Task for Claude Code: run the "neural retrieve-and-rerank" job on Kaggle (GPU) with the Kaggle CLI

Paste this whole file into Claude Code as it is. Every command is ready to run.

```text
KAGGLE_USER = rohanpagadala
DATA_REF    = manideep3183/er-test-bundle     (shared with rohanpagadala; change only if step 3 tells you to)
```

---

## 0. Context (read first; you do not need to write any code)

- Team project: Amazon ML Challenge 2026, business entity resolution. For every Source-1 business
  in the test set, find its matching Source-2/3 records. Metric: macro F0.5 per business.
- The team's main pipeline runs on another Kaggle account. **This job is an independent second
  approach**: a fine-tuned bi-encoder retrieves candidates, a fine-tuned cross-encoder
  (xlm-roberta-base) decides. It is trained with synthetic "decoys" that mimic the test set.
- **All code is written and smoke-tested.** It lives in this repository (branch `round3-and-rerank`):
  - `er/src/rerank.py`: the approach;
  - `scripts/kaggle_rerank.sh`: what runs on Kaggle;
  - `scripts/push_rerank_job.sh`: builds and pushes the Kaggle notebook;
  - `docs/RERANK_APPROACH.md`: explanation, run times and settings.
- **Your job is only to run it with the Kaggle CLI, watch it and report back.**

## 1. Rules

1. **Use the Kaggle CLI only.** No browser, no Kaggle web UI, no other cloud.
2. **Do not edit any code** (`er/`, `scripts/`, `utils/`). If something fails, collect the error and
   report it; the only allowed changes are the `ER_*` settings in the table of section 6.
3. Keep every Kaggle dataset and notebook **private**. Never print or commit a Kaggle token.
4. **Do not submit anything to the competition.** The team submits.
5. Download only the small files named in section 5 (the network is slow). Nothing else.
6. Check the job's status **every 15 minutes, not more often.**

## 2. Set up (about 2 minutes)

```bash
git clone -b round3-and-rerank https://github.com/rohanpagadala/amazon_ml_challenge.git
cd amazon_ml_challenge
kaggle --version                 # Kaggle CLI must be installed and on PATH (pip install kaggle)
kaggle datasets list --mine      # must list your datasets = the token works
```

Also needed on this machine: `bash`, `python3`, `tar`, `base64`. On Windows, use Git Bash or WSL.

## 3. Data: the notebook needs one Kaggle dataset with the competition TSVs

It must contain `train/train_source1.tsv` … `train/train_ground_truth.tsv` and
`test/test_source1.tsv` … `test/test_source3.tsv`, at any folder depth.

**3a. The team's private dataset, already shared with rohanpagadala (use this).**
```bash
kaggle datasets files manideep3183/er-test-bundle --page-size 50 | grep -E "test_source1|train_ground_truth"
```
If both files are listed, use `DATA_REF=manideep3183/er-test-bundle` and go to step 4.

**3b. Only if 3a fails** (403 / not found): first report it (the share may not have taken effect).
If the team says so, upload your own copy of the competition data instead:
```bash
# needs the competition files locally in <DATA>/train/*.tsv and <DATA>/test/*.tsv
mkdir -p er_data_upload && cd <DATA>/.. && zip -qr "$OLDPWD/er_data_upload/er_data.zip" "$(basename <DATA>)/train" "$(basename <DATA>)/test" && cd -
kaggle datasets init -p er_data_upload
# edit er_data_upload/dataset-metadata.json: "title": "er-competition-data", "id": "rohanpagadala/er-competition-data"
kaggle datasets create -p er_data_upload          # private by default; processing takes a few minutes
kaggle datasets status rohanpagadala/er-competition-data     # wait for "ready"
```
Then use `rohanpagadala/er-competition-data` in place of `manideep3183/er-test-bundle` in step 4. The notebook unpacks the zip itself if
Kaggle keeps it zipped.

## 4. Push the job (from the repository root)

```bash
bash scripts/push_rerank_job.sh rohanpagadala manideep3183/er-test-bundle
```

Expected output: `Kernel version 1 successfully pushed.` and a URL for `rohanpagadala/er-rerank-job`.

The notebook is a private script kernel with **GPU T4 ×2** and **internet on**, and the dataset
attached. It runs by itself on Kaggle; closing this machine does not stop it. Your account needs
phone verification for GPU and internet, and about 6 h of free weekly GPU quota.

## 5. Watch it, then fetch the results

```bash
kaggle kernels status rohanpagadala/er-rerank-job                # every 15 minutes
bash scripts/kaggle_logs.sh rohanpagadala/er-rerank-job 60 40     # readable last 40 log lines
```
The helper follows a running job for 60 seconds, or prints the finished log.

Log lines start with `[rr hh:mm:ss +Nm]`, and each stage ends with `<stage>: OK`. Expected order,
with rough times:

| Stage | Time | What the log shows |
|---|---|---|
| setup | ~5 min | `python 3.13 | torch 2.14.0+cu… | GPUs 2` |
| prepare | ~8 min | train sample `S1=330,664 (lockbox=49,424)` |
| bi_train | 15-45 min | `bi step … loss …` falling |
| bi_encode | ~20 min | `encoded … in …s` |
| retrieve | ~20 min | `candidate recall train india / us` (hopefully ≥ 0.98) |
| rr_train | 60-75 min | `rr epoch 0 step … loss …` falling |
| rr_score | 1.5-2 h | `scored test france / india / us` |
| decide | ~10-15 min | `LOCKBOX half B … test-like … | plain …`, `CHECKS: PASS` |
| validate | ~3 min | `PASS — no blocking issues found` |

Total is about 5-6 h. When the status is `COMPLETE` (or `ERROR`), download only the small files:

```bash
kaggle kernels output rohanpagadala/er-rerank-job -p rr_results \
  --file-pattern '^(status\.txt|report\.txt|rr_matching_results\.tsv\.gz|logs/.*)$'
```

About 40 MB. Leave `rr_candidate_pairs.tsv.gz` and `rr_test_scores.parquet` on Kaggle unless the team asks.

## 6. If something goes wrong

Re-pushing with the same command creates a new version of the same notebook, starting from scratch.

| Symptom (in `status.txt` or the logs) | What to do |
|---|---|
| `STOP: no GPU` | Your account has no GPU access (phone verification / quota). Report it. |
| `STOP: no internet` | Phone-verify the Kaggle account, then re-push. |
| `competition data not found` / `train/ and test/ TSVs not found` | Wrong `DATA_REF` or the dataset isn't attached; redo step 3. |
| `CUDA out of memory` in `rr_train` | `ER_RR_BATCH=32 bash scripts/push_rerank_job.sh rohanpagadala manideep3183/er-test-bundle` |
| `CUDA out of memory` in `bi_train` | `ER_BI_BATCH=128 bash scripts/push_rerank_job.sh rohanpagadala manideep3183/er-test-bundle` |
| Status `ERROR` near 12 h (time limit) | `ER_RR_CAP=10 ER_RR_POS=300000 ER_RR_NEG=400000 bash scripts/push_rerank_job.sh rohanpagadala manideep3183/er-test-bundle` |
| `WARNING: train sample differs` | The data is a different copy; the run continues. Mention it in the report. |
| Anything else (Python traceback, `STOP: …`) | Do **not** patch the code. Fetch `status.txt` and `logs/` (section 5 command) and report the last 40 lines of the failing log. |

## 7. Report back to the team (paste this filled in)

1. The notebook URL and its final status, with the total run time.
2. `status.txt`, all lines.
3. From `report.txt`:
   - the `candidate recall train …` lines;
   - the `LOCKBOX half B …` line and the per-country lines under it;
   - the `wrote …/output_rr: N matches` line.
4. The validator result: the `PASS` line.
5. The local path of `rr_results/rr_matching_results.tsv.gz`.
