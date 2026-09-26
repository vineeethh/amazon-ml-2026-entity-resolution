# Task for Claude Cowork: run steps 10-13 on a Kaggle GPU notebook and bring the output TSVs to this Mac

## Setup (owner)

```text
Kaggle account : the owner's, signed in to kaggle.com in the browser Cowork uses,
                 phone-verified (Kaggle requires it for GPU and internet)
Folders to grant Cowork: ~/Desktop/amazon_ml_challenge-main  and  ~/Downloads
```

---

## 1. Goal and what "done" means

You finish a machine-learning pipeline whose training is already done, and bring its two output
files to this Mac. Done means all of these are true:

1. A Kaggle notebook version finished with `DONE` as the last line of its log, and its output contains
   `er_results.tar.gz`, `12_predict.log` (with `CHECKS: PASS`) and `13_validate.log` (with `PASS`).
2. These two files are on this Mac, with a verified checksum and 1,732,544 data rows each:
   - `~/Desktop/amazon_ml_challenge-main/final_output/matching_results.tsv`
   - `~/Desktop/amazon_ml_challenge-main/final_output/candidate_pairs.tsv`
3. No Kaggle session is still running (it would use up the weekly GPU quota).
4. You give the final report in section 9.

Your job ends there. Do not upload or submit anything to the competition, and do not build any
submission package: the owner does that.

## 2. Context (read before acting)

- Project: Amazon ML Challenge 2026, business entity resolution. For every test Source-1 business,
  find its matching Source-2/3 records. Pipeline: blocking, then multilingual embeddings (GPU),
  then pair features, then LightGBM, then a decision rule.
- Steps 1-9 are done. The trained model, token maps and decision rule are committed in
  `er/artifacts/`. Lockbox macro-F0.5 is 0.9770. **Nothing is retrained.**
- Steps 10-13 run on the test split: embed (GPU, the slow one), features, predict and validate.
- Background docs in the granted folder: `continuation.md`, `er/README.md` (sections 3-4 and 8).
- **Everything to upload is already prepared** in one file:
  `~/Desktop/amazon_ml_challenge-main/_transfer/er_sagemaker_bundle.zip`
  - size 1,101,504,910 bytes (1.1 GB)
  - SHA-256 `48272744647e931ff5113b93288606182c4c20b8f8f3532bd265df635d64146b`
  - It unpacks to `amazon_ml_challenge-main/` with `er/` (code and artifacts), `utils/` (validator),
    `dataset/` (train and test TSVs) and `scripts/`. Despite the name, it is also the Kaggle bundle.
- **`scripts/kaggle_run.sh` does all the work** inside the notebook, from one cell:
  1. It checks the machine: GPU, RAM, disk, internet.
  2. It copies the code to `/kaggle/tmp/er_run/` (the data stays in `/kaggle/input`).
  3. It builds a Python 3.13 environment with the pinned packages, choosing a torch build that matches the GPU driver,
     and confirms the GPU works.
  4. It restores the trained model, then rebuilds the test inputs (steps 1, 3 and 9), checking every count against the Mac run.
  5. It runs steps 10-13, printing a `[progress]` line every 10 min.
  6. It checks the results and writes `er_results.tar.gz` plus the key logs to `/kaggle/working`
     (the notebook's Output).
  - Any problem ends the run with a line starting `[kaggle] STOP:`.
- A parallel run may be going on this Mac, started by Claude Code in VS Code, in `er/.venv`, `er/work`,
  `er/output` and `er/logs` of the local folder. **Never touch those four paths.** Put Kaggle
  results only in `_transfer/kaggle_results/` and `final_output/`.

## 3. Hard rules

1. **Never run** `mine`, `train`, `tune`, `all`, or any command with `--split train`, and never
   edit `er/src/` or `er/artifacts/`. The notebook cell in section 6 is the whole job. Only add the
   `export` lines that section 8 names.
2. The script refuses to run unless `lightgbm` is 4.7.0 and `scikit-learn` is 1.9.1 (the saved model needs them).
   Never work around that check.
3. Never tune anything on test output. If a check fails, read the `STOP:` line and use section 8.
   Anything not listed there: stop and report.
4. Keep the dataset and the notebook **Private**. Never publish them, share them or make them public.
5. Fair play (organizers' rule): no external lookups of businesses. The only internet downloads
   are pip packages, Python, and the `intfloat/multilingual-e5-small` weights (MIT license) from Hugging Face.
6. **Human checkpoints.** Ask the owner and keep working on other steps while you wait:
   - (a) Kaggle sign-in or phone verification;
   - (b) dragging the bundle into the "New Dataset" upload (section 5), because you cannot use the native macOS file picker;
   - (c) before deleting anything on Kaggle.
7. For exact numbers, open the text files in the notebook's Output tab (preview) rather than reading
   a screenshot of the log.

## 4. Phase A: account check (about 2 min)

1. kaggle.com → profile picture → Settings. Confirm the phone is verified. If not, stop at checkpoint (a):
   without it, Kaggle offers no GPU and no internet.
2. Note the GPU quota left this week. The editor shows it under Session options, or in Settings.
   This run needs about 3-4 h of GPU time. If fewer than 5 h are left, tell the owner before starting.

## 5. Phase B: private dataset with the bundle (about 10 min)

1. kaggle.com → Datasets → **New Dataset**. Tell the owner (checkpoint b): "Please drag
   `~/Desktop/amazon_ml_challenge-main/_transfer/er_sagemaker_bundle.zip` into this upload box."
2. Settings: title `er-test-bundle`, visibility **Private** → Create. Wait until processing finishes
   (a few minutes for 1.1 GB).
3. Open the dataset page and look at its files. Kaggle usually unzips archives, so either you see
   `amazon_ml_challenge-main/` with `dataset/`, `er/`, `scripts/` and `utils/`, or you see the `.zip` itself.
   The notebook handles both. Note which one you see.

## 6. Phase C: the notebook, then one committed run (about 3 h, unattended)

6.1 kaggle.com → Code → **New Notebook**. Rename it `er-test-run` (keep it Private).

6.2 Right panel **Session options** (or the Settings menu):
- **Accelerator: GPU T4 x2**. Not P100: recent torch builds may not support it.
- **Internet: On**.
- Leave the rest at defaults.

6.3 Right panel → **Add Input** → Your Work / Datasets → `er-test-bundle` → Add.

6.4 Delete everything in the first cell and type exactly this (no indentation; `%%bash` must be the
first line of the cell):

```bash
%%bash
S=$(find /kaggle/input -name kaggle_run.sh | head -n 1)
if [ -z "$S" ]; then mkdir -p /kaggle/tmp && cd /kaggle/tmp && python3 -m zipfile -e "$(find /kaggle/input -name '*.zip' | head -n 1)" . && S=$(find /kaggle/tmp -name kaggle_run.sh | head -n 1); fi
echo "script: $S"
bash "$S" 2>&1 | tee /kaggle/working/run.log
exit ${PIPESTATUS[0]}
```

The editor may auto-insert closing quotes or brackets as you type. Before going on, read the cell back and
make sure it matches the block above character for character.

6.5 Top right → **Save Version** → **Save & Run All (Commit)** → Save. This runs the notebook unattended
on a fresh GPU machine, for up to 12 h, and does not depend on the browser tab.

6.6 **Stop the interactive session** that the editor itself started: the power icon or the session menu → Stop session.
Otherwise it burns GPU quota in parallel with the commit.

6.7 **Monitor.** Every ~15 min, open the running version (notebook page → Versions, or "View active events" →
the running version) and read the newest log lines. The expected order:

| Stage | Log lines | Time on Kaggle (estimate) |
|---|---|---|
| Machine checks | `[kaggle] machine checks`, GPU = Tesla T4, RAM ~29-31 GB, free disk | 1 min |
| Environment | `installing torch==2.14.0 (cuXXX)`, `lightgbm 4.7.0 \| scikit-learn 1.9.1`, `GPU: Tesla T4 OK` | 5-10 min |
| Rebuild | `prepare check ... OK` ×3, then 6 normalize counts, then `block check ... OK` ×3 | 5-10 min |
| Step 10 embed | `=== ... embed --split test --country france` (then us, india) and `=== exit 0`; `[progress]` lines listing `work/emb/*.npy`; then `emb check ... OK` ×6 | 1-1.5 h |
| Step 11 features | `=== ... features ...` ×3, each `=== exit 0` | 15-30 min |
| Step 12 predict | `=== ... predict`, `=== exit 0` | 20-40 min |
| Step 13 validate, then pack | `--- summary`: pairs per country, the `predicted matches per S1` table, `CHECKS: PASS`, the validator's PASS, and the last line `[kaggle ...] DONE` | 5 min |

If the version fails or the log shows `[kaggle] STOP:`, go to section 8.

## 7. Phase D: bring the TSVs to this Mac

7.1 Open the finished version → **Output** tab. It should list `er_results.tar.gz`, `er_results.sha256`,
`11_feat_test.log`, `12_predict.log`, `13_validate.log` and `run.log`. Open `12_predict.log` and
`13_validate.log` in the preview and confirm `CHECKS: PASS` and `PASS`. Note the hash in `er_results.sha256`.

7.2 Download `er_results.tar.gz` (download icon next to the file). It lands in `~/Downloads`.
If the browser asks where to save, choose Downloads.

7.3 In your sandbox:
```bash
cd "<granted folder>" && mkdir -p _transfer/kaggle_results final_output
shasum -a 256 <Downloads>/er_results.tar.gz        # must equal the hash in er_results.sha256
tar -xzf <Downloads>/er_results.tar.gz -C _transfer/kaggle_results   # gives output/ and logs/
cp _transfer/kaggle_results/output/matching_results.tsv _transfer/kaggle_results/output/candidate_pairs.tsv final_output/
python3 -c "import sys; [print(f, sum(1 for _ in open(f, 'rb')) - 1, 'rows') for f in sys.argv[1:]]" final_output/*.tsv   # 1732544 each
```
Use `sha256sum` if `shasum` does not exist in your sandbox.

7.4 Make sure no session is running: kaggle.com → Code → your notebook shows no active session.
The commit machine shuts down by itself. Keep the dataset and the notebook; deleting them waits for checkpoint (c).

## 8. Troubleshooting (use only these fixes, otherwise stop and report)

A fix of the form "add `export X=...`" means: open the notebook in the editor, add that line as the
**second** line of the cell (right after `%%bash`), then Save Version → Save & Run All again, and stop
the interactive session again. Every commit starts on a fresh machine, so the environment and rebuild
(~20 min) repeat. That is expected.

| Symptom | Fix |
|---|---|
| `STOP: no GPU` | Session options → Accelerator = GPU T4 x2, then commit again |
| `STOP: no internet` | Session options → Internet = On. If the switch is missing, the phone is not verified (checkpoint a) |
| `STOP: only N GB free at /kaggle/tmp/er_run` | Report the number. Do not point `ER_BASE` at `/kaggle/working`: it holds only 20 GB |
| `STOP: dataset/ not found` or `script:` is empty | Check the dataset files (section 5.3) and that the input is attached (6.3) |
| `STOP: could not install a CUDA torch` or `pip install of requirements failed` | Report the lines above the STOP (the tail of the pip log is printed there) |
| `STOP: wrong lightgbm / scikit-learn version` | Stop and report. Do not change versions |
| `STOP: torch cannot use the GPU` | Report the torch and driver lines printed above it |
| `STOP: prepare/normalize/block ... differ` | Stop and report the check lines. Do not continue |
| `STOP: block <country> failed` (exit 137, out of RAM) | Add `export ER_BLOCK_CHUNK=10000` |
| `CUDA out of memory` in the embed log | Add `export ER_EMB_BATCH=256 ER_EMB_SCORE_GB_K=1` |
| features or predict `exit 137` / "Killed" / the kernel dies on memory | Add `export ER_FEAT_CHUNK=500000` |
| `GPU top-k disagrees with CPU` | Stop and report. Do not switch to CPU |
| `emb check ... MISMATCH` | Commit again unchanged (fresh machine) |
| `STOP: no 'CHECKS: PASS'` or the validator does not PASS | Stop and report the exact lines from `er_logs_failed.tar.gz` or the log. Do not edit outputs |
| The version stops at the 12 h limit or with no clear error | Report the last 40 log lines |

## 9. Final report (send when done, or when blocked)

1. The notebook and version used, its run time, and the GPU quota used and left.
2. Step 10: the texts/s rate if it was printed, the `emb check` lines, and any warnings.
3. Step 11: pairs per country and the total candidate pairs.
4. Step 12: the `predicted matches per S1 by country` table, verbatim, and the `CHECKS` line. Say whether France looks
   like US and India (mean matches and share empty). Flag it if France differs by more than about 2×.
5. Step 13: the validator's result.
6. The full paths of the two TSVs in `final_output/`, their row counts, and the SHA-256 of `er_results.tar.gz`.
7. Anything still running on Kaggle (should be nothing), and anything you need from the owner.
