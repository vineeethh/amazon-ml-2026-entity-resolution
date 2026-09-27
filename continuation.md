# Continuation: finish the run (steps 10-13), submit, improve

## Round 3 v3 (2026-09-27, branch `round3-v3`): current best, leaderboard 0.957 (round 3: 0.955)

Based on commit `2159aef` of `round3-and-rerank` (before the round-4 commits). Reports of the runs below:
[er/artifacts/round3_v3/](er/artifacts/round3_v3/).

**Measured on the real data** (`scripts/push_analysis_job.sh`, report `decoy_report.txt`):
- House-number decoys: same name + street as an S1 with the number shifted up by k in **{1,2,3,4,5,7,9,11,13,21}**
  only, identically in train and test. In train, same name + street with number +1..25 are 94% non-matches,
  with -25..-1 99% matches. Train already holds ~160k of them; test has ~1.5-1.9x the rate (US 0.23 per S1).
- One word added or swapped in the name at the S1's exact address is **96-99.6% a true match** in train (noise adds
  "services", "center"; in France "groupe", "fils", "associes"). So these are not decoys.

**Changes** (commits on this branch): house-number fingerprint `first_kset` and stage-2 sibling features (a candidate
with the same name as a strong sibling at a number k lower is the decoy); name-word features (word frequency, swap
similarity); wider rule grid; stage-2 probabilities saved; synthetic train decoys available but **off** (on, they teach
the opposite of the data: runs v1/v2 lost ~3-6% of France's matches).

| Lockbox (same sample, never tuned on) | round 3 (LB 0.955) | **v3** |
|---|---|---|
| stage 2, test-like / plain | 0.98485 / 0.98672 | **0.98614 / 0.98760** |
| India / US (test-like) | 0.98074 / 0.98758 | **0.98201 / 0.98890** |
| test matches | 5,915,194 | 5,873,214 |

Submit `s2_matching_results.tsv.gz` (unzipped, renamed `matching_results.tsv`); not `s2fr` (unvalidated). A
house-number veto on the final matches was measured on the lockbox and **lowers** the score (it removed 153 true
matches for 3 decoys): do not apply it. Candidate recall is the remaining cap (India 0.977, US 0.993).

**Run it on Kaggle** (all compute there; repo root, kaggle CLI logged in as `<user>`, a collaborator on the dataset):

```bash
bash scripts/push_smoke_job.sh <user> manideep3183/er-test-bundle        # ~30 min CPU: every stage on a 2% real sample
ER_KERNEL_SLUG=er-round3-v3 bash scripts/push_round3_job.sh <user> manideep3183/er-test-bundle   # ~3 h on T4 x2
bash scripts/push_post_job.sh <user> manideep3183/er-test-bundle <user>/er-round3-v3   # optional: veto check
bash scripts/push_analysis_job.sh <user> manideep3183/er-test-bundle     # optional: re-measure the decoys
```

The round-3 job encodes every record itself on both GPUs (~44 min) unless an `er-embed-job` kernel is passed as a
third argument. Outputs land in the kernel's Output tab: `s1_/s2_/s2fr_matching_results.tsv.gz`,
`candidate_pairs.tsv.gz`, `report.txt`, `status.txt`, `p2_*.parquet` (stage-2 probabilities).

---

Written 2026-09-25 18:40 IST, during the first full local run on an M4 MacBook (10 cores, 16 GB).
The run guide is [er/README.md](er/README.md); this file says where that run stopped and how
anyone can finish it, on any Apple Silicon Mac, without retraining.

## 1. Where things stand

| Steps | Status |
|---|---|
| 1-9 | **Done** on the M4. The results that took time (token maps, trained model, decision rule) are committed in [er/artifacts/](er/artifacts/), with the logs. |
| 10-13 | **Started** on the M4 at 18:27 with `er/run_test_steps.sh`; step 10 alone takes ~3.5 h there, so it finishes around 22:30-23:00 if that laptop stays on. If it does not, continue on another Mac (§2). |

Scores so far (train data; the lockbox is 15% of the sample that no tuning ever saw):

| | Score | Ceiling (all true pairs in the candidate list) |
|---|---|---|
| **LOCKBOX macro F0.5** | **0.9770** | |
| India | 0.9711 | 0.9917 |
| US | 0.9809 | 0.9977 |
| LOCO India / US (model never saw that country; stand-in for France) | 0.9527 / 0.9738 | |
| Candidate recall, `all` (step 6) | India 0.9757, US 0.9922 | |

Decision rule: `{"method": "thr", "t1": 0.6, "t2": 0.7}`. Expect France roughly 0.95-0.97.

## 2. Continue on another Mac, from step 10, without retraining

`er/work/` is not in git: 6.7 GB, 22 files over GitHub's 100 MB limit. It is not needed:

- the train side (steps 2, 4-8, ~40 min) is replaced by `er/artifacts/`;
- the test-side inputs of steps 1, 3 and 9 are rebuilt in ~4 min. Checked on the M4: the rebuilt
  `work/raw/test_*` and `work/norm/test_*` are identical to the originals; the step 9 candidate
  list differs by 0.01% of pairs (ties broken differently), which does not matter.

Needs: Apple Silicon, 16 GB RAM or more (24 GB+ is comfortable), ~15 GB free disk,
Python 3.11-3.14, internet once (the 470 MB embedding model), and the competition `dataset/`.

```bash
git clone https://github.com/rohanpagadala/amazon_ml_challenge.git
cd amazon_ml_challenge
# copy the competition data in: dataset/train/*.tsv and dataset/test/*.tsv (not in git)
cd er
python3 -m venv .venv          # 3.11-3.14; if older: brew install python@3.13 && python3.13 -m venv .venv
source .venv/bin/activate && pip install -U pip && pip install -r requirements.txt
python -c "import torch; print('mps:', torch.backends.mps.is_available())"   # must print True
source .env.sh                 # every new terminal: cd <repo>/er && source .env.sh
mkdir -p logs work/model

# restore the results of steps 2, 7, 8
cp artifacts/maps.json work/ && cp artifacts/model/* work/model/

# rebuild the test-side inputs of steps 1, 3, 9 (~4 min)
python -m src.run prepare                2>&1 | tee logs/01_prepare.log     # TSV -> parquet, ~30 s
python -m src.run normalize --split test 2>&1 | tee logs/03_norm_test.log   # uses work/maps.json, ~80 s
for c in france us india; do python -m src.run block --split test --country $c; done 2>&1 | tee logs/09_block_test.log

# steps 10-13 in one go; stops at the first failure
bash run_test_steps.sh 2>&1 | tee logs/run_test_steps.out
```

On AWS SageMaker (Linux, NVIDIA GPU) instead: [docs/sagemaker.md](docs/sagemaker.md).

Checks after the rebuild:
- prepare: test S1 1,732,544 / S2 4,887,273 / S3 5,082,316 rows.
- normalize: test S1 france 259,452 / us 663,106 / india 809,986; pool france 1,434,993 /
  us 3,817,031 / india 4,717,565.
- block: 22-23 candidates per S1 in each country. India peaks near 19 GB of RAM; on 16 GB it
  swaps but finishes (45 s on the M4).

**Do not run** `mine`, `normalize --split train`, `block/embed/features --split train`, `train`
or `tune` on the new machine: they replace the committed maps and model, and new maps would make
the test text differ from what the model was trained on. To retrain instead, run all of
README §3 from step 1 (~40 min before step 10 on the M4).

## 3. Steps 10-13: what they do, what to check

`run_test_steps.sh` runs these in order, one country at a time, and writes `logs/10_*` to
`logs/13_*` plus time and peak RAM per command. Follow along with `tail -f logs/run_test_steps.out`.

| Step | What it does | Check | Time on the M4 |
|---|---|---|---|
| 10 embed | Encodes every test S1/S2/S3 record (`multilingual-e5-small`, Apple GPU) into `work/emb/test_*.npy` (~9 GB), then an exact nearest-neighbour search adds candidates (`work/cand/emb_test_*`) | Each country prints two `encoded` lines and `emb candidates`; no `GPU top-k disagrees`; the script's `emb check` lines all say OK | ~3.5 h (France 17 min, US 75, India 120) |
| 11 features | Union of blocking and embedding candidates (`work/cand/all_test_*` = `candidate_pairs.tsv`) plus 45 pair features (`work/feat/test_*`), built in 1M-pair slices | `features test <country>: N pairs, 45 cols`; about 31 pairs per S1 (France ~8M, US ~20M, India ~25M) | ~10-15 min (estimate) |
| 12 predict | Scores every pair with the committed model, applies the decision rule, writes `output/matching_results.tsv` and `output/candidate_pairs.tsv`, runs format checks | **`CHECKS: PASS`**; France's matches per S1 similar to US and India | ~10-30 min (estimate) |
| 13 validate | The organizers' `utils/validate_submission.py --check-ids` | **PASS** | a few min |

An M5 or M5 Pro is faster, mostly in step 10. Keep the Mac on power; the script uses `caffeinate`.

If something fails:

| Symptom | Fix |
|---|---|
| `embed` exits 139 (segfault, no traceback) | Some module imported `lightgbm` at the top of a file; keep it inside the functions in `src/model.py` (two OpenMP libraries crash torch on macOS) |
| `GPU top-k disagrees with CPU` | Report it. Correct but slow fallback: `ER_EMB_DEVICE=cpu` |
| `features` killed or swapping hard | `export ER_FEAT_CHUNK=500000` and rerun that country (values do not change) |
| `emb check ... MISMATCH` | Delete that `.npy` and rerun the script; finished encodings are reused, not redone |
| Anything else | Stop and read the step's log in `er/logs/`; do not tune anything on test |

## 4. After step 13: submit

1. **Leaderboard:** upload `er/output/matching_results.tsv` in the Portal; it should show `SCORED`.
2. **Final zip** (layout required by the organizers' README):

   ```text
   <team_name>_submission.zip
   ├── output/matching_results.tsv, output/candidate_pairs.tsv    <- er/output/
   ├── code/business_entity_resolution/src/, README.md, requirements.txt
   └── Documentation_template.md                                  <- filled in; blank copy in docs/
   ```

   ```bash
   cd <repo>
   T=<team_name>_submission && rm -rf $T && mkdir -p $T/output $T/code/business_entity_resolution
   cp er/output/matching_results.tsv er/output/candidate_pairs.tsv $T/output/
   cp -r er/src er/README.md er/requirements.txt er/.env.sh er/run_test_steps.sh $T/code/business_entity_resolution/
   find $T -name __pycache__ -prune -exec rm -rf {} +
   cp docs/Documentation_template.md $T/          # after filling it in
   (cd $T && zip -qr ../$T.zip .)
   ```

   The package must regenerate both outputs from the data using only that folder. `er/README.md`
   assumes the data at `../dataset` and the validator at `../utils`; before zipping, add a line
   to the packaged README saying to point `ER_DATA` at the folder holding `train/` and `test/`.
3. **Methodology document:** fill in `docs/Documentation_template.md`. Material: er/README.md §0
   (pipeline) and §8 (results), and §1 above. Model-license rule (MIT/Apache 2.0, up to 8B
   parameters): `intfloat/multilingual-e5-small` is MIT, ~118M parameters; LightGBM is MIT. No
   external lookup of any kind is used; the only download is those model weights.

## 5. What to improve next (largest expected gain first)

1. **The classifier and decision rule.** They lose the most: 0.021 (India) and 0.017 (US) below
   the candidate ceiling. Start with error analysis on the out-of-fold predictions
   (`work/model/train_preds.parquet` on the machine that trained): which false merges and which
   misses, and on which features. F0.5 punishes false merges most. Tune only on out-of-fold
   predictions, then confirm once on the lockbox.
2. **France.** LOCO loses 2.5 points against in-country scores. After step 12, look at France's
   matches per S1 and read a sample of French pairs. Check that French legal forms (SARL, SAS,
   SA, EURL, SCI ...) and address words (rue, avenue, boulevard ...) are handled in
   `src/normalize.py`; this run did not verify it.
3. **Candidate recall.** It costs the least: at most +0.008 (India) and +0.002 (US) even if
   perfect. A bigger embedding model (`multilingual-e5-base`) measured 366 min to encode test on
   the M4 (estimated 45-90 min on Kaggle's 2x T4), and train must be re-encoded and the model
   retrained. Only worth it after 1 and 2.
4. **Small known gap:** transliterated legal forms (`pra li`, `jnrl`) stay in `name_core` for
   native-script Indian names.

Any change to `src/normalize.py` or `src/mine.py` means rerunning everything for both splits
(README §4). A retrained model must be copied back into `er/artifacts/` so others stay in sync.

## 6. Repository map

```text
continuation.md             this file
README.md                   older Kaggle-notebook description; points to er/README.md
pipeline.ipynb              older Kaggle notebook (not used)
docs/Documentation_template.md   organizers' methodology template (blank)
docs/sagemaker.md           steps 10-13 on AWS SageMaker
utils/validate_submission.py     organizers' validator
er/README.md                run guide; §8 = first-run results, changes and timings
er/run_test_steps.sh        steps 10-13 in one command
er/.env.sh                  environment for every terminal
er/requirements.txt         pinned versions (Python 3.11-3.14)
er/src/                     pipeline code
er/artifacts/maps.json      mined token maps (step 2, ER_MIN_SWAP=60)
er/artifacts/model/         trained LightGBM + isotonic calibration + feature list + decision rule
er/artifacts/logs/          logs of steps 1-9 and the speed benchmark
```
