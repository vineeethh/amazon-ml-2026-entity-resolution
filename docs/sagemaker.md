# Running steps 10-13 on AWS SageMaker

Finishes the test run on a cloud GPU instead of the Mac, using the trained model committed in
`er/artifacts/`. No retraining. Same flow as [../continuation.md](../continuation.md) §2, adapted
to SageMaker Studio (Linux, NVIDIA GPU).

Estimates (not measured on AWS): ~30-60 min of setup, then ~1-1.5 h of running on
`ml.g5.2xlarge` (A10G GPU, 8 vCPU, 32 GB RAM, about $1.5 per hour). Stop the space when done.

## 1. One-time AWS setup (console)

1. **GPU quota.** Service Quotas → Amazon SageMaker → "Studio JupyterLab Apps running on
   ml.g5.2xlarge instance". If it is 0, request 1. New accounts often start at 0 and the request
   can take hours to days; `ml.g4dn.2xlarge` (T4, slower, cheaper) is the fallback.
2. **Studio.** SageMaker AI → Domains → create a domain if none (quick setup), then open Studio.
3. **JupyterLab space.** Studio → JupyterLab → Create space. Instance `ml.g5.2xlarge`,
   **storage 50 GB** (the default 5 GB is far too small: data 2.3 GB, Python packages ~6 GB,
   work files ~17 GB). Run the space and open it.
4. **Data.** On the Mac, zip the competition data (the zip must contain `dataset/train/` and
   `dataset/test/`):
   ```bash
   cd <folder that contains dataset/> && zip -qr dataset.zip dataset -x "*.DS_Store"
   ```
   Upload `dataset.zip` to S3 (console → S3 → the `sagemaker-<region>-<account>` bucket → Upload).
   For a zip this size, uploading to S3 is more reliable than the JupyterLab file browser.
5. **GitHub token.** The repo is private: GitHub → Settings → Developer settings → Fine-grained
   tokens → read-only "Contents" access to `amazon_ml_challenge`. Paste it as the password when
   `git clone` asks.

## 2. In the JupyterLab terminal

```bash
cd ~
git clone https://github.com/rohanpagadala/amazon_ml_challenge.git     # user: rohanpagadala, password: the token
cd amazon_ml_challenge
aws s3 cp s3://<your-bucket>/dataset.zip . && unzip -q dataset.zip && rm dataset.zip
ls dataset/train dataset/test          # train_source1-3 + train_ground_truth; test_source1-3

cd er
python3 --version                      # needs 3.11-3.14
# if older:  conda create -y -p ~/py313 python=3.13 && ~/py313/bin/python -m venv .venv   (then skip the next line)
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt       # on Linux, torch brings its CUDA libraries (~3 GB)
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must be True

source .env.sh
export ER_EMB_SCORE_GB=3               # 24 GB GPU and 32 GB RAM: bigger search blocks are faster
mkdir -p logs work/model

# restore the results of steps 2, 7, 8 (token maps, trained model, decision rule)
cp artifacts/maps.json work/ && cp artifacts/model/* work/model/

# rebuild the test-side inputs of steps 1, 3, 9 (a few minutes; identical to the Mac's)
python -m src.run prepare                2>&1 | tee logs/01_prepare.log
python -m src.run normalize --split test 2>&1 | tee logs/03_norm_test.log
for c in france us india; do python -m src.run block --split test --country $c; done 2>&1 | tee logs/09_block_test.log

# steps 10-13; nohup keeps it running if the browser tab closes
nohup bash run_test_steps.sh > logs/run_test_steps.out 2>&1 &
tail -f logs/run_test_steps.out        # Ctrl-C stops watching, not the run
```

Checks are the same as on the Mac (continuation.md §2-3):
- prepare: test S1 1,732,544 / S2 4,887,273 / S3 5,082,316 rows.
- block: 22-23 candidates per S1.
- step 10: `embedding model ... on cuda`, no `GPU top-k disagrees`, all `emb check` lines OK.
- step 12: `CHECKS: PASS`. Step 13: `PASS`.

Do not run `mine`, `normalize --split train`, the train-side `block/embed/features`, `train`
or `tune`: they would replace the committed model (continuation.md §2).

## 3. Get the results and stop paying

```bash
cd ~/amazon_ml_challenge/er
tail -5 logs/12_predict.log logs/13_validate.log
aws s3 cp output/ s3://<your-bucket>/er_output/ --recursive
```

Download `matching_results.tsv` and `candidate_pairs.tsv` from S3 (or right-click them in the
JupyterLab file browser → Download). Then **stop the space** (Studio → JupyterLab → Stop). A
running `ml.g5.2xlarge` keeps billing, idle or not; delete the space when finished (its 50 GB
volume is billed too).

## Things to watch

- **Idle shutdown.** If the domain has an auto-shutdown setting, a quiet terminal can count as
  idle. Keep the tab open or turn it off for this space.
- **Untested path.** The code has only run on the Apple GPU so far. The CUDA branch is the same
  code (`device()` picks `cuda` first), and the GPU top-k self-check stops the run if a search
  result is wrong. If `embed` crashes, `export ER_EMB_DEVICE=cpu` is correct but slow.
- **Internet.** The first `embed` downloads `intfloat/multilingual-e5-small` (~470 MB) from
  Hugging Face. A domain in VPC-only mode without internet access blocks this.
