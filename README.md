# Business Entity Resolution — Amazon ML Challenge 2026

Match every Source-1 business record to its noisy copies in Source 2 and Source 3 (0 to many each), across the
US and India in training and an unseen third country, France, in test. Records carry only a name, an address and a
country; names are abbreviated, transliterated from native scripts, typo'd, re-ordered or given a trade name.
The metric is **macro F0.5 over Source-1 entities**: a false merge costs four times a missed link, and predicting
nothing for a business with no copies scores a full 1.0.

**Best leaderboard score: 0.957** (round 3 v3, this code).

## Results

| Submission | What changed | Leaderboard |
|---|---|---|
| 1 | LightGBM pair matcher, rare-key + embedding candidates | 0.893 |
| 2 | Decoy correction at prediction time: p divided by the train-vs-test density ratio | 0.910 |
| 3 | Matcher retrained with test-like weights on non-matches | 0.941 |
| 4 | Round 3: XGBoost + cross-encoder + group-level second stage | 0.955 |
| **5** | **v3: house-number decoy fingerprint, sibling features, name-word features** | **0.957** |

Round 3 vs v3 on the held-out lockbox (the same 49,424 training entities, never used for tuning):

| | Round 3 | v3 |
|---|---|---|
| Macro F0.5, test-like weighting / plain | 0.98485 / 0.98672 | **0.98614 / 0.98760** |
| India / US (test-like) | 0.98074 / 0.98758 | **0.98201 / 0.98890** |

The lockbox runs about 0.03 above the leaderboard (the test holds France and more decoys); in the one comparison so
far, v3's lockbox gain (+0.0013) showed up on the leaderboard as +0.002.

## How it works

Every S2/S3 record is either a noisy copy of exactly one S1 business or a distractor (EDA: zero exclusivity
violations, all true pairs within one country). So for each S1 we find its copies, and each copy goes to one S1.

```text
prepare     TSV -> parquet; a 15% cluster sample of train entities with folds and a lockbox
normalize   cleaned views per record: transliteration (anyascii), legal forms and honorifics removed, mined
            abbreviation maps (limited->ltd, praivet->pvt), house numbers, blocking keys
candidates  CPU: rare shared keys, both directions   +   GPU: multilingual-e5-small nearest neighbours
            (~37 candidates per S1; recall of true pairs: India 0.977, US 0.993)
features    ~50 pair features: string similarities of every view, house-number relations, embedding cosine,
            name-word features, rank/gap among the S1's other candidates
shift       a train-vs-test classifier; its density ratio re-weights train non-matches to test's decoy density
stage 1     XGBoost (GPU), 5-fold out-of-fold on the sample, isotonic calibration
cross-enc.  multilingual MiniLM reading both records together, scores the uncertain pairs
stage 2     XGBoost over stage-1 probability, cross-encoder score and group features: how each candidate agrees
            with the S1's other candidates (house number, name) - including the decoy fingerprint below
decision    each copy keeps its best S1; per S1, first match needs p >= t1, further matches p >= t2, with
            t1/t2 chosen on out-of-fold predictions with a test-like weighted F0.5 (v3: 0.2 / 0.5)
```

## What the data showed (v3)

Measured on the real data with `scripts/push_analysis_job.sh`
([report](er/artifacts/round3_v3/decoy_report.txt)), rather than assumed:

- **House-number decoys have a fingerprint.** Records with an S1's exact name and street but the house number
  shifted **up** by k occur only for k in **{1, 2, 3, 4, 5, 7, 9, 11, 13, 21}**, identically in train and test. In
  train, +1..25 shifts are 94% non-matches while -1..-25 shifts are 99% matches (plain noise). v3 turns this into a
  feature (`first_kset`) and into stage-2 **sibling features**: a candidate with the same name as a strong
  candidate of the same S1 but a number k higher is the decoy, and the other one the original. This is one round of
  message passing between candidates, the graph step that gave the Foursquare Location Matching winners their
  largest gain.
- **A one-word name change is noise, not a decoy.** At the S1's exact address, a name with one word added or
  swapped is a true match 96-99.6% of the time (noise adds "services", "center"; in France "groupe", "fils").
  Name-word features (how common the changed word is, how alike the swapped words are) let the model tell a typo
  from a different business.
- **What did not work.** Synthetic training decoys that changed name words taught the model the opposite of the data
  (two runs lost 3-6% of France's matches); they are kept in `er/src/decoys.py` but off. A rule that vetoes
  shifted-number matches after the model removed 153 true matches for 3 decoys, because v3 already rejects them.
- **What is left.** Candidate recall caps India (2.3% of its true pairs never become candidates), and India
  predicts 5% fewer matches per S1 than train has.

## Repository layout

```text
er/src/            the pipeline: config, io_utils, normalize, mine, block, embed, features, model, decide,
                   shift, stack (stages 1-2), ce (cross-encoder), decoys, rerank (alternative), run (CLI)
er/artifacts/      mined token maps, the first-run LightGBM (used as a calibration anchor), logs;
                   round3_v3/ holds the final run's report, chosen rule and the measurements above
scripts/           Kaggle jobs: push_*_job.sh builds and pushes a kernel, kaggle_*.sh is what runs inside it
utils/             the organizers' submission validator
docs/              organizers' README, EDA report, retrieve-and-rerank design, SageMaker guide, write-up template
er/README.md       step-by-step local run on an Apple Silicon Mac (original round-1 pipeline)
continuation.md    run history and where things stand
*_PROMPT.md        hand-off prompts used to run jobs on AWS / Kaggle; pipeline.ipynb is an early notebook
```

## Running it

The data is not in git. On Kaggle it is the dataset `manideep3183/er-test-bundle` (repo + `dataset/train` and
`dataset/test` TSVs); locally put the TSVs in `dataset/train/` and `dataset/test/`.

**On Kaggle** (GPU T4 x2; the Kaggle CLI logged in as a collaborator on that dataset), from the repo root:

```bash
bash scripts/push_smoke_job.sh <user> manideep3183/er-test-bundle        # CPU, ~30 min: every stage on a 2% real sample
ER_KERNEL_SLUG=er-round3-v3 bash scripts/push_round3_job.sh <user> manideep3183/er-test-bundle   # GPU, ~3 h
```

The round-3 job writes to the kernel's Output tab: `s2_matching_results.tsv.gz` (**the submission**, unzip and
rename to `matching_results.tsv`), `candidate_pairs.tsv.gz`, `report.txt` (lockbox scores, chosen rule),
`status.txt` (one line per stage) and `p2_*.parquet` (stage-2 probabilities). Optional jobs:
`push_analysis_job.sh` re-measures the decoys, `push_post_job.sh` scores the veto on a finished run.

**Locally**: see [er/README.md](er/README.md) (`python -m src.run <stage>` from `er/`: prepare, normalize, block,
embed, features, then `shift`, `s1`, `ce_train`, `ce_score`, `s2` for round 3). Check outputs before submitting:

```bash
python utils/validate_submission.py -m output/matching_results.tsv -c output/candidate_pairs.tsv -t dataset/test --check-ids
```

Main settings (environment variables, see `er/src/config.py`): `ER_TRAIN_FRAC` (sample share, 0.15),
`ER_TOPK_FWD` / `ER_EMB_TOPK_FWD` (candidates per source, 10 / 6 on Kaggle), `ER_EMB_MODEL`, `ER_DECOY_RATE` (0),
`ER_CE_TRAIN_MIN` (cross-encoder training budget, minutes).

## Compliance

No external data, lookups or APIs; everything is learned from the provided files. Pretrained models, all within the
MIT / Apache-2.0 and 8B-parameter limits: `intfloat/multilingual-e5-small` (MIT, 118M),
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M), and in the alternative
retrieve-and-rerank path `FacebookAI/xlm-roberta-base` (MIT, 278M). LightGBM (MIT), XGBoost (Apache-2.0).
