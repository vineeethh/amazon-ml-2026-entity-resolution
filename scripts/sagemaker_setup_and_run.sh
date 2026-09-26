#!/usr/bin/env bash
# SageMaker (Linux + NVIDIA GPU): set up Python, restore the committed model, rebuild the
# test-side inputs of steps 1, 3 and 9, then start steps 10-13 in the background.
# Run from the repo root:   bash scripts/sagemaker_setup_and_run.sh 2>&1 | tee setup.log
# Safe to rerun: a working .venv is kept, the rebuild is skipped once done, and finished
# encodings (er/work/emb/*.npy) are reused by run_test_steps.sh.
# Never runs mine / train / tune or anything on the train split (continuation.md section 2).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/er" || exit 1
mkdir -p logs work/model
say() { echo "[setup $(date '+%T')] $*"; }
die() { echo "[setup] STOP: $*"; exit 1; }

pid=$(cat logs/run_test_steps.pid 2>/dev/null || true)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    die "steps 10-13 are already running (pid $pid); watch them with: bash scripts/status.sh"
fi

# ---- 0. machine -------------------------------------------------------------------------
say "machine checks"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    || die "no NVIDIA GPU visible (nvidia-smi failed): the space is not on a GPU instance"
nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
ram=$(free -g | awk '/Mem:/ {print $2}')
disk=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
echo "RAM ${ram} GB, free disk ${disk} GB, $(nproc) vCPU"
[ "$disk" -ge 30 ] || die "only ${disk} GB free disk; need 30+ (the space needs ~60 GB storage)"
[ "$ram" -ge 30 ] || say "WARNING: under 30 GB RAM; if block/features get killed see the troubleshooting table"
command -v perl >/dev/null || die "perl missing: run  conda install -y -c conda-forge perl  then rerun"
[ -f ../dataset/test/test_source1.tsv ] && [ -f ../dataset/train/train_source1.tsv ] \
    || die "dataset/ not found next to er/"
[ -f artifacts/model/lgb.txt ] && [ -f artifacts/maps.json ] || die "er/artifacts/ incomplete"

# ---- 1. Python 3.11-3.14 + pinned packages ----------------------------------------------
if [ ! -x .venv/bin/python ]; then
    PY=${PY:-}
    if [ -z "$PY" ]; then
        for p in python3.13 python3.12 python3.11 python3.14 python3; do
            if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)'; then
                PY=$p; break
            fi
        done
    fi
    [ -n "$PY" ] || die "no Python 3.11-3.14. Run: conda create -y -p ~/py313 python=3.13  then: PY=~/py313/bin/python3 bash scripts/sagemaker_setup_and_run.sh"
    say "creating .venv with $($PY --version)"
    "$PY" -m venv .venv || die "python -m venv failed"
fi
source .venv/bin/activate
if ! python -c "import torch, polars, rapidfuzz, anyascii, sentence_transformers, sklearn" 2>/dev/null \
   || ! python -c "import lightgbm" 2>/dev/null; then
    say "installing requirements (torch with CUDA is ~3 GB, takes a few minutes)"
    pip install -q -U pip
    pip install --no-cache-dir -r requirements.txt > logs/00_pip.log 2>&1 \
        || { tail -20 logs/00_pip.log; die "pip install failed, full log in er/logs/00_pip.log"; }
fi
python -c "
import lightgbm, sklearn
print('lightgbm', lightgbm.__version__, '| scikit-learn', sklearn.__version__)
assert lightgbm.__version__ == '4.7.0', 'lightgbm must be exactly 4.7.0 (the saved model)'
assert sklearn.__version__ == '1.9.1', 'scikit-learn must be exactly 1.9.1 (iso.pkl)'
" || die "wrong lightgbm / scikit-learn version"
python -c "
import sys, torch
print('python', sys.version.split()[0], '| torch', torch.__version__, '| torch CUDA build', torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit('torch cannot use the GPU (usually: torch CUDA build newer than the driver)')
print('GPU:', torch.cuda.get_device_name(0))
" || die "torch.cuda.is_available() is False: see troubleshooting 'cuda False'"

# ---- 2. environment (same settings as the Mac run) --------------------------------------
set +u; source .env.sh; set -u
export ER_EMB_SCORE_GB=${ER_EMB_SCORE_GB_SM:-3}      # 24 GB GPU / 32 GB RAM: bigger search blocks
echo "ER_DATA=$ER_DATA ER_WORK=$ER_WORK ER_OUT=$ER_OUT ER_MIN_SWAP=$ER_MIN_SWAP ER_EMB_SCORE_GB=$ER_EMB_SCORE_GB"

# ---- 3. committed results of steps 2, 7, 8 ----------------------------------------------
cp artifacts/maps.json work/ && cp artifacts/model/* work/model/ || die "could not restore artifacts"
say "restored work/maps.json and work/model/ from artifacts/"

# ---- 4. rebuild test-side inputs of steps 1, 3, 9 ---------------------------------------
if [ -f work/.rebuild_done ]; then
    say "test-side rebuild already done (delete er/work/.rebuild_done to redo it)"
else
    say "step 1: prepare (~1 min)"
    python -m src.run prepare 2>&1 | tee logs/01_prepare.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "prepare failed, see er/logs/01_prepare.log"
    python - <<'EOF' || die "prepare: test row counts differ from the Mac run"
import sys, polars as pl
want = {"s1": 1_732_544, "s2": 4_887_273, "s3": 5_082_316}
bad = 0
for r, w in want.items():
    n = pl.scan_parquet(f"work/raw/test_{r}.parquet").select(pl.len()).collect().item()
    print(f"  prepare check test {r} {n:>10,} vs {w:>10,}", "OK" if n == w else "MISMATCH")
    bad += n != w
sys.exit(1 if bad else 0)
EOF
    say "step 3: normalize --split test (~2 min)"
    python -m src.run normalize --split test 2>&1 | tee logs/03_norm_test.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "normalize failed, see er/logs/03_norm_test.log"
    for want in "test s1 france: 259,452" "test s1 us: 663,106" "test s1 india: 809,986" \
                "test pool france: 1,434,993" "test pool us: 3,817,031" "test pool india: 4,717,565"; do
        grep -q "$want" logs/03_norm_test.log || die "normalize: expected '$want'"
    done
    say "step 9: block --split test, one country at a time (~2 min)"
    : > logs/09_block_test.log
    for c in france us india; do
        python -m src.run block --split test --country "$c" 2>&1 | tee -a logs/09_block_test.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || die "block $c failed, see er/logs/09_block_test.log"
    done
    # Mac run: france 5,695,053 / us 14,750,215 / india 18,633,385 pairs (ties may move ~0.01%)
    python - <<'EOF' || die "block: pair counts far from the Mac run"
import re, sys
want = {"france": 5_695_053, "us": 14_750_215, "india": 18_633_385}
got = {m[0]: int(m[1].replace(",", "")) for m in
       re.findall(r"block test (\w+): .*?pairs=([\d,]+)", open("logs/09_block_test.log").read())}
bad = 0
for c, w in want.items():
    g = got.get(c, 0)
    ok = abs(g - w) / w < 0.005
    print(f"  block check {c:7s} {g:>12,} vs Mac {w:>12,}", "OK" if ok else "OFF")
    bad += not ok
sys.exit(1 if bad else 0)
EOF
    touch work/.rebuild_done
fi

# ---- 5. steps 10-13 in the background ---------------------------------------------------
nohup bash run_test_steps.sh > logs/run_test_steps.out 2>&1 &
echo $! > logs/run_test_steps.pid
say "steps 10-13 started in the background (pid $!). Closing the browser tab does not stop it."
say "watch with:  bash scripts/status.sh      (from $ROOT)"
