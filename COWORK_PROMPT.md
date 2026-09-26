# Task for Claude Cowork: run steps 10-13 on AWS SageMaker and bring the output TSVs to this Mac

## Setup (owner)

```text
AWS account    = <aws-account-id> (console user Manideep3183), currently on the SageMaker AI dashboard
                 in Asia Pacific (Hyderabad) ap-south-2, with 0 domains / 0 spaces.
Folders to grant Cowork: ~/Desktop/amazon_ml_challenge-main  and  ~/Downloads
```

---

## 1. Goal and what "done" means

You finish a machine-learning pipeline whose training is already done, and bring its two output
files to this Mac. Done means all of these are true:

1. `er/logs/12_predict.log` on SageMaker contains `CHECKS: PASS`, and `er/logs/13_validate.log` contains `PASS`.
2. These two files are on this Mac, with a verified checksum and 1,732,544 data rows each:
   - `~/Desktop/amazon_ml_challenge-main/final_output/matching_results.tsv`
   - `~/Desktop/amazon_ml_challenge-main/final_output/candidate_pairs.tsv`
3. The SageMaker JupyterLab space is **stopped**, so it no longer bills.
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
  They are scripted in `er/run_test_steps.sh`.
- Background docs in the granted folder: `continuation.md`, `docs/sagemaker.md`, `er/README.md` (sections 3-4 and 8).
- **Everything to upload is already prepared** in one file:
  `~/Desktop/amazon_ml_challenge-main/_transfer/er_sagemaker_bundle.zip`
  - size 1,101,504,910 bytes (1.1 GB)
  - SHA-256 `48272744647e931ff5113b93288606182c4c20b8f8f3532bd265df635d64146b`
  - It unpacks to `amazon_ml_challenge-main/` with `er/` (code and artifacts), `utils/` (validator),
    `dataset/` (train and test TSVs), `docs/` and `scripts/`. No GitHub clone is needed.
- Helper scripts inside the bundle; run each from the repo root on SageMaker:
  - `scripts/sagemaker_setup_and_run.sh`: machine checks, Python venv and pinned packages, GPU check,
    restores the artifacts, rebuilds the test-side inputs with automatic count checks, then starts
    steps 10-13 in the background with `nohup`.
  - `scripts/status.sh`: a one-screen progress report. The first line is
    `STATUS: RUNNING`, `DONE` or `STOPPED - FAILED`.
  - `scripts/collect_results.sh <bucket>`: checks the gates, packs `output/` and `logs/` into
    `er/er_results.tar.gz`, and copies it to S3.
- A parallel run may be going on this Mac, started by Claude Code in VS Code, in `er/.venv`, `er/work`,
  `er/output` and `er/logs` of the local folder. **Never touch those four paths.** Put SageMaker
  results only in `_transfer/sagemaker_results/` and `final_output/`.

## 3. Hard rules

1. **Never run** `mine`, `train`, `tune`, `all`, or any command with `--split train`. Never
   edit `er/src/` or `er/artifacts/`. Steps 10-13 and the scripts above are the whole job.
2. Keep `lightgbm==4.7.0` and `scikit-learn==1.9.1` exactly, because the saved model depends on them. The only
   package change allowed is swapping torch to a different CUDA build (troubleshooting, row "cuda False").
3. Never tune anything on test output. If a check fails, stop, collect the log tail and report.
   Use only the fixes in the troubleshooting table.
4. Spend: run **one** GPU space at a time, no bigger than needed. Do not create IAM users or access keys.
   Do not make any bucket or object public. Do not upload the data anywhere except the S3 bucket in section 5.
5. Fair play (organizers' rule): no external lookups of businesses. The only internet downloads
   are pip packages and the `intfloat/multilingual-e5-small` weights (MIT license) from Hugging Face.
6. **Human checkpoints.** Ask the owner and keep working on other steps while you wait:
   - (a) AWS sign-in or MFA prompts;
   - (b) dragging the bundle into the S3 upload page (section 5.3), because you cannot use the native macOS file picker;
   - (c) before submitting any quota increase request;
   - (d) before deleting any AWS resource.
7. Read terminal output carefully. For exact numbers, open the log file in the JupyterLab file
   browser (text editor view) rather than reading a screenshot of the terminal.

## 4. Phase A: choose region and instance (about 5 min, no waiting on quotas)

The run needs an NVIDIA GPU instance with **at least 32 GB RAM** (block/features on India peak about 19 GB).
Candidates, in order of preference:

| Instance | GPU | RAM | Rough price |
|---|---|---|---|
| `ml.g5.2xlarge` | A10G 24 GB | 32 GB | ~$1.5-2/h |
| `ml.g6.2xlarge` | L4 24 GB | 32 GB | similar |
| `ml.g4dn.2xlarge` | T4 16 GB | 32 GB | cheaper, slower |
| `ml.g5.4xlarge` | A10G | 64 GB | only if nothing above is available |

1. Open **Service Quotas → AWS services → Amazon SageMaker** in the console, in region **ap-south-2**
   (current). Search each instance type and read the **Applied account-level quota value** of:
   - `Studio JupyterLab Apps running on <type> instance` (Plan A, Studio)
   - `<type> for notebook instance usage` (Plan B, classic notebook instance)
2. Use the first region, instance type and plan combination with a value **≥ 1**. Check regions in this order:
   **ap-south-2** (current), then **ap-south-1** (Mumbai), then **us-east-1**. If a type does not appear in a
   region's list, it is not offered there.
3. If every value is 0: stop at checkpoint (c). Tell the owner and propose a quota request of 1 for
   `Studio JupyterLab Apps running on ml.g5.2xlarge instance` and for `ml.g4dn.2xlarge`, both in ap-south-1.
   Say plainly that approval can take hours to days, and that the Mac run is the fallback.
   Do not sit and wait: after reporting, poll the request every 30 min, for at most 3 h.
4. Write down `REGION`, `INSTANCE` and `PLAN`. Do everything below in `REGION`: switch the console region
   selector, top right. Set `BUCKET = sagemaker-<REGION>-<aws-account-id>`.

## 5. Phase B: bucket, upload, domain (about 15 min, run in parallel)

5.1 **S3 bucket.** S3 → Create bucket → name `BUCKET`, region `REGION`, keep "Block all public
access" ON, defaults otherwise. The name must contain `sagemaker`: the default SageMaker role
can read only such buckets.

5.2 **Plan A only: domain.** SageMaker AI (not "SageMaker Unified Studio") → Domains → Create domain
→ **Set up for single user (Quick setup)**. This gives public internet access, which the Hugging Face and pip
downloads need, and a default execution role. It takes 5-10 min to reach `InService`. Do 5.3 meanwhile.

5.3 **Upload the bundle (checkpoint b).** Open the bucket → Upload, and tell the owner:
"Please drag `~/Desktop/amazon_ml_challenge-main/_transfer/er_sagemaker_bundle.zip` onto this page,
set the destination folder to `er/`, and click Upload." The target is `s3://BUCKET/er/er_sagemaker_bundle.zip`.
Continue with 5.4 while it uploads. Confirm the object size is 1,101,504,910 bytes.

- If the owner is not available, use this automatic route instead:
  1. Open **CloudShell** from the console bottom bar and run:
     ```bash
     python3 -c "import boto3; from botocore.config import Config; print(boto3.client('s3', region_name='REGION', config=Config(signature_version='s3v4')).generate_presigned_url('put_object', Params={'Bucket': 'BUCKET', 'Key': 'er/er_sagemaker_bundle.zip'}, ExpiresIn=10800))" > put_url.txt
     ```
     Substitute the real values.
  2. Actions → Download file → `put_url.txt`. It lands in `~/Downloads/`.
  3. From your sandbox run
     `curl --fail -T "<granted folder>/_transfer/er_sagemaker_bundle.zip" "$(cat <Downloads>/put_url.txt)" && echo UPLOAD_OK`.
  4. If your sandbox has no network, ask the owner to paste the same one-liner, with real `~/` paths, into
     Terminal, or to ask Claude Code in VS Code to run it.

5.4 **Plan A only: idle shutdown.** Once the domain is `InService`, open Domain → App Configurations
(or Domain settings) → JupyterLab → idle shutdown. Turn it **off**, or set it to the maximum. An idle-looking
terminal must not kill a 1-2 h run.

## 6. Phase C: the GPU space and the run (about 15 min setup, then about 1-1.5 h unattended)

6.1 **Plan A (Studio):**
1. Domain → User profiles → the default profile → Launch → Studio.
2. JupyterLab → Create JupyterLab space. Name it `er-test`, private.
3. Settings: instance `INSTANCE`, image = latest **SageMaker Distribution**, **storage 60 GB**. The default 5 GB is far too
   small. If 60 exceeds the allowed maximum, raise the maximum in Domain settings → Storage.
4. Run space → Open JupyterLab → File → New → Terminal.

**Plan B (notebook instance):**
1. SageMaker AI → Notebook → Notebook instances → Create.
2. Settings: instance `INSTANCE`, volume size **60 GB**, the newest Amazon Linux platform, IAM role "Create a new role" with access to
   `BUCKET`. Internet access: enabled.
3. Open JupyterLab → Terminal. Work under `/home/ec2-user/SageMaker`, the only large disk: use that path instead of `~` below.

6.2 **In the terminal** (replace `BUCKET`):

```bash
cd ~ && aws s3 cp s3://BUCKET/er/er_sagemaker_bundle.zip . && sha256sum er_sagemaker_bundle.zip
```
The hash must be `48272744647e931ff5113b93288606182c4c20b8f8f3532bd265df635d64146b`. If it differs, redo the upload.

```bash
python3 -m zipfile -e er_sagemaker_bundle.zip . && rm er_sagemaker_bundle.zip && cd ~/amazon_ml_challenge-main
bash scripts/sagemaker_setup_and_run.sh 2>&1 | tee setup.log
```

The script takes about 10-15 min. Success looks like this, in order:
- the GPU name and RAM ≥ 30 GB;
- `lightgbm 4.7.0 | scikit-learn 1.9.1`;
- `GPU: <name>`;
- `prepare check ... OK` ×3;
- `block check ... OK` ×3;
- the last line, `steps 10-13 started in the background`.

Any `STOP:` line means it did not start. Match the message in section 8.

6.3 **Monitor.** Run `cd ~/amazon_ml_challenge-main && bash scripts/status.sh` every ~10 min, no more often.
Expected progress:
- **Step 10 (embed):** for each of france, us and india, two `encoded ... (N/s)` lines and `emb candidates`,
  then `emb check ... OK` ×6. Most of the time goes here. Note the texts/s rate.
- **Step 11 (features):** `features test <country>: N pairs, 45 cols`, with France ~8M, US ~20M and India ~25M pairs.
- **Step 12 (predict):** `predicted matches per S1 by country` (a small table) and `CHECKS: PASS`.
- **Step 13 (validate):** `PASS`.
- Final status: `STATUS: DONE`.

If status says `STOPPED - FAILED`, read its "problems" section and the failing log, then use section 8.
`run_test_steps.sh` is safe to rerun: `cd er && source .env.sh && export ER_EMB_SCORE_GB=3 && nohup bash run_test_steps.sh > logs/run_test_steps.out 2>&1 & echo $! > logs/run_test_steps.pid`.
Finished encodings are reused on a rerun.

## 7. Phase D: bring the TSVs to this Mac, stop billing

7.1 On SageMaker: `cd ~/amazon_ml_challenge-main && bash scripts/collect_results.sh BUCKET`.
It must end with `[collect] done`. Note the SHA-256 it prints.

7.2 Download: S3 console → `BUCKET/er/er_results.tar.gz` → Download. It lands in `~/Downloads`.
- If Chrome asks where to save, choose Downloads.
- Alternative: in the JupyterLab file browser, right-click `er/er_results.tar.gz` → Download.

Then on the Mac side, in your sandbox:
```bash
cd "<granted folder>" && mkdir -p _transfer/sagemaker_results final_output
shasum -a 256 <Downloads>/er_results.tar.gz        # must equal the hash from 7.1
tar -xzf <Downloads>/er_results.tar.gz -C _transfer/sagemaker_results   # gives output/ and logs/
cp _transfer/sagemaker_results/output/matching_results.tsv _transfer/sagemaker_results/output/candidate_pairs.tsv final_output/
python3 -c "import sys; [print(f, sum(1 for _ in open(f, 'rb')) - 1, 'rows') for f in sys.argv[1:]]" final_output/*.tsv   # 1732544 each
```
Use `sha256sum` if `shasum` does not exist in your sandbox.

7.3 **Stop the space now.** Studio → JupyterLab → `er-test` → Stop. For Plan B, stop the notebook instance.
Confirm it shows Stopped. Keep the bucket, the space and the domain. Deleting any of them waits for the
owner at checkpoint (d).

## 8. Troubleshooting (use only these fixes, otherwise stop and report)

| Symptom | Fix |
|---|---|
| Space fails with `ResourceLimitExceeded` | Quota is 0 for that type: go back to Phase A, next type or region |
| Domain creation fails in ap-south-2 | Delete the failed domain (checkpoint d) and use ap-south-1 |
| `STOP: no NVIDIA GPU visible` | The space is on a CPU instance: stop it, edit the instance type, and run again |
| `STOP: only N GB free disk` | Stop the space, raise storage to 60 GB, and run again. Files in home persist |
| `STOP: no Python 3.11-3.14` | Run `conda create -y -p ~/py313 python=3.13`, then `PY=~/py313/bin/python3 bash scripts/sagemaker_setup_and_run.sh` |
| `STOP: perl missing` | Run `conda install -y -c conda-forge perl`, then rerun the script |
| `pip install failed` | Read `er/logs/00_pip.log`. If a pinned version does not exist for Linux or this Python, report exactly which one. You may only change torch (next row) |
| **cuda False** (`torch.cuda.is_available() is False`) | 1) `nvidia-smi` and note "CUDA Version: X.Y". 2) `source er/.venv/bin/activate && pip uninstall -y torch && pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cuXYZ`, where cuXYZ is the highest build at download.pytorch.org/whl/torch/ that is ≤ X.Y (e.g. cu126, cu128). 3) If 2.14.0 has no such build, use the newest torch that does, and report it. 4) Rerun the setup script |
| Hugging Face download fails or times out | The domain has no internet (VPC-only). Recreate it with Quick setup |
| `CUDA out of memory` in embed | `export ER_EMB_BATCH=256 ER_EMB_SCORE_GB_SM=1.5`, then rerun the setup script (it skips finished parts) |
| A step is `Killed` or exits 137 (RAM) | For features: `export ER_FEAT_CHUNK=500000`. For block: set `BLOCK_CHUNK = 10000` in `er/src/config.py` on SageMaker only (it does not change values), `rm er/work/.rebuild_done`. Rerun the setup script |
| `GPU top-k disagrees with CPU` | Stop and report. Do not switch to CPU without the owner's OK (it takes hours) |
| `emb check ... MISMATCH` | Delete that `er/work/emb/test_<role>_<country>.npy` and rerun run_test_steps.sh (section 6.3) |
| `CHECKS: FAIL` or validator not PASS | Stop and report the exact lines. Do not edit outputs by hand |
| Space stopped or restarted mid-run | Files in home persist. Rerun `bash scripts/sagemaker_setup_and_run.sh`: it reuses the venv, skips the rebuild and resumes encodings |
| Presigned upload `403` / expired | Regenerate the URL (section 5.3). Its region must match the bucket's region |

## 9. Final report (send when done, or when blocked)

1. Region, plan and instance used, the time from space start to stop, and the approximate cost.
2. Step 10: texts/s per country, the `emb check` lines, and any warnings.
3. Step 11: pairs per country and the total candidate pairs.
4. Step 12: the `predicted matches per S1 by country` table, verbatim, and the `CHECKS` line. Say whether France looks
   like US and India (mean matches and share empty). Flag it if France differs by more than about 2×.
5. Step 13: the validator's result.
6. The full paths of the two TSVs in `final_output/`, their row counts, and the SHA-256 of the results archive.
7. What is still billing (should be only the stopped space's storage and the S3 bucket), and the exact
   console steps for the owner to delete the space, domain and bucket once they no longer need them.
