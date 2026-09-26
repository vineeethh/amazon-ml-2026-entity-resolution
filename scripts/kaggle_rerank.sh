#!/usr/bin/env bash
# Kaggle GPU notebook (GPU T4 x2): the alternative approach, neural retrieve-and-rerank
# (er/src/rerank.py, explained in docs/RERANK_APPROACH.md). Self-contained: the only Kaggle input is
# the competition data (a folder with train/ and test/ TSVs); the code (er/src, maps.json, the
# organizers' validator) is embedded in the notebook built by scripts/push_rerank_job.sh.
# Outputs in /kaggle/working:
#   rr_matching_results.tsv.gz   the submission file (validated with the organizers' validator)
#   rr_candidate_pairs.tsv.gz    the pairs the cross-encoder scored
#   rr_test_scores.parquet       calibrated pair probabilities >= 0.01 (for ensembling with round 3)
#   report.txt (recall, validation scores), status.txt, logs/
# Local smoke test: ER_SMOKE=1, run from er/ with .venv active and ER_DATA/ER_WORK/ER_OUT/ER_KOUT set.
set -uo pipefail
T0=$SECONDS
SMOKE=${ER_SMOKE:-0}
OUT=${ER_KOUT:-/kaggle/working}
mkdir -p "$OUT/logs"
: > "$OUT/status.txt"
say() { echo "[rr $(date '+%T') +$(( (SECONDS - T0) / 60 ))m] $*"; }
die() { echo "[rr] STOP: $*" | tee -a "$OUT/status.txt"; cp logs/*.log "$OUT/logs/" 2>/dev/null; exit 1; }
mark() { echo "$1: $2 (+$(( (SECONDS - T0) / 60 )) min)" | tee -a "$OUT/status.txt"; }
run() {   # run <log name> <command...>: logs to logs/ and $OUT/logs; returns the command's exit code
    local name=$1 log=logs/$1.log; shift
    say "start $name :: $*"
    local t0=$SECONDS
    "$@" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    echo "  ($(( (SECONDS - t0) / 60 )) min, exit $rc)" | tee -a "$log"
    cp "$log" "$OUT/logs/" 2>/dev/null
    return "$rc"
}

if [ "$SMOKE" = 0 ]; then
    DATA_IN=${ER_DATA_IN:?}; SRC_TGZ=${ER_SRC_TGZ:?}
    BASE=/kaggle/tmp/er_rr
    mkdir -p "$BASE"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "no GPU (Accelerator must be GPU T4 x2)"
    drv=$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*" | grep -o "[0-9]*\.[0-9]*$")
    say "data $DATA_IN; driver CUDA $drv, RAM $(free -g | awk '/Mem:/ {print $2}') GB, $(nproc) vCPU"
    curl -sf -m 30 -o /dev/null https://pypi.org/simple/pip/ || die "no internet (enable_internet must be true)"
    [ -f "$DATA_IN/train/train_source1.tsv" ] && [ -f "$DATA_IN/test/test_source1.tsv" ] || die "train/ and test/ TSVs not found in $DATA_IN"
    REPO=$BASE/repo
    rm -rf "$REPO" && mkdir -p "$REPO" && tar -xzf "$SRC_TGZ" -C "$REPO" 2>/dev/null || die "could not unpack the code"
    ln -s "$DATA_IN" "$REPO/dataset"
    cd "$REPO/er" || exit 1
    mkdir -p logs work
    export UV_CACHE_DIR=$BASE/uv-cache PIP_NO_CACHE_DIR=1
    pip install -q uv || die "pip install uv failed"
    uv venv -q .venv --python 3.13 || python3 -m venv .venv || die "no venv"
    PYV=.venv/bin/python
    tv=""
    for tag in cu130 cu129 cu128 cu126 cu124; do
        v=${tag#cu}; need="${v:0:2}.${v:2}"
        python3 -c "import sys; a, b = '$need', '$drv'; sys.exit(0 if tuple(map(int, a.split('.'))) <= tuple(map(int, b.split('.'))) else 1)" || continue
        uv pip install -q --python $PYV torch==2.14.0 --extra-index-url "https://download.pytorch.org/whl/$tag" >> logs/00_pip.log 2>&1 && { tv=$tag; break; }
    done
    [ -n "$tv" ] || { tail -20 logs/00_pip.log; die "could not install a CUDA torch"; }
    grep -v -i "^torch==" requirements.txt > "$BASE/req.txt"
    uv pip install -q --python $PYV -r "$BASE/req.txt" >> logs/00_pip.log 2>&1 || { tail -20 logs/00_pip.log; die "pip install failed"; }
    source .venv/bin/activate
    python -c "
import sys, torch, transformers, lightgbm, sklearn
print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__,
      '| scikit-learn', sklearn.__version__, '| GPUs', torch.cuda.device_count())
assert torch.cuda.is_available()
" || die "environment check failed"
    export ER_DATA=../dataset ER_WORK=work ER_OUT=output
    mkdir -p work && cp artifacts/maps.json work/ || die "maps.json missing"
fi
mkdir -p logs
export PYTHONUNBUFFERED=1 ER_MIN_SWAP=60
OUTS=$(dirname "$ER_OUT")
mark setup OK

run 01_prepare python -m src.run prepare || die "prepare failed"
if [ "$SMOKE" = 0 ] && ! grep -q "sample: S1=330,664 (lockbox=49,424) pool=1,545,689" logs/01_prepare.log; then
    mark prepare "WARNING: train sample differs from the team's (different data?) - continuing"
fi
run 03_norm_train python -m src.run normalize --split train || die "normalize train failed"
run 03_norm_test python -m src.run normalize --split test || die "normalize test failed"
mark prepare OK

run 10_bi_train  python -m src.rerank bi_train  || die "bi-encoder training failed";  mark bi_train OK
run 11_bi_encode python -m src.rerank bi_encode || die "bi-encoder encoding failed";  mark bi_encode OK
run 12_retrieve  python -m src.rerank retrieve  || die "retrieval failed";            mark retrieve OK
run 20_rr_train  python -m src.rerank rr_train  || die "cross-encoder training failed"; mark rr_train OK
run 21_rr_score  python -m src.rerank rr_score  || die "cross-encoder scoring failed";  mark rr_score OK
run 30_decide    python -m src.rerank decide    || die "decision stage failed";        mark decide OK

d=$OUTS/output_rr
if run 40_validate python ../utils/validate_submission.py -m "$d/matching_results.tsv" -c "$d/candidate_pairs.tsv" \
        -t "$ER_DATA/test" --check-ids; then
    gzip -c "$d/matching_results.tsv" > "$OUT/rr_matching_results.tsv.gz"
    gzip -c "$d/candidate_pairs.tsv" > "$OUT/rr_candidate_pairs.tsv.gz"
    mark validate PASS
else
    mark validate FAILED
fi
cp work/rr/rr_test_scores.parquet work/rr/report.txt "$OUT/" 2>/dev/null
cp logs/*.log "$OUT/logs/" 2>/dev/null
cat "$OUT/status.txt"
ls -lh "$OUT"
say "DONE"
exit 0
