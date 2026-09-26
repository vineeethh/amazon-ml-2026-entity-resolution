#!/usr/bin/env bash
# Kaggle GPU notebook (GPU T4 x2), round 3: the stacked matcher (er/src/stack.py, er/src/ce.py) on the
# embeddings of er-embed-job. Small outputs in /kaggle/working:
#   s1_matching_results.tsv.gz    stage 1: XGBoost (GPU) + decoy weights, rule tuned on the test-like estimate
#   s2_matching_results.tsv.gz    stage 2: + cross-encoder + group features + no-match model
#   s2fr_matching_results.tsv.gz  stage 2 + France self-training (unvalidated)
#   candidate_pairs.tsv.gz, report.txt (test-like estimates), status.txt, compare.txt, logs/
# Steps after stage 1 are optional: a failure is logged and the remaining variants still run.
# Env (Kaggle): ER_IN (repo in the er-test-bundle dataset), ER_EMB_IN (er-embed-job output), ER_SRC_TGZ.
# Local smoke test: ER_SMOKE=1, run from er/ with .venv active and ER_DATA/ER_WORK/ER_OUT/ER_KOUT set.
set -uo pipefail
T0=$SECONDS
SMOKE=${ER_SMOKE:-0}
OUT=${ER_KOUT:-/kaggle/working}
mkdir -p "$OUT/logs"
: > "$OUT/status.txt"
say() { echo "[r3 $(date '+%T') +$(( (SECONDS - T0) / 60 ))m] $*"; }
die() { echo "[r3] STOP: $*" | tee -a "$OUT/status.txt"; exit 1; }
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

EMB_IN=""
if [ "$SMOKE" = 0 ]; then
    IN=${ER_IN:?}; EMB_IN=${ER_EMB_IN:?}; SRC_TGZ=${ER_SRC_TGZ:?}
    BASE=/kaggle/tmp/er_r3
    mkdir -p "$BASE"
    # ---- machine
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "no GPU (Accelerator must be GPU T4 x2)"
    drv=$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*" | grep -o "[0-9]*\.[0-9]*$")
    say "driver CUDA $drv, RAM $(free -g | awk '/Mem:/ {print $2}') GB, disk $(df -BG --output=avail "$BASE" | tail -1 | tr -dc 0-9) GB, $(nproc) vCPU"
    curl -sf -m 30 -o /dev/null https://pypi.org/simple/pip/ || die "no internet"
    [ -f "$EMB_IN/MANIFEST.sha256" ] || die "er-embed-job output not found at $EMB_IN"
    # ---- code: repo copy + round-3 src; data stays in /kaggle/input
    REPO=$BASE/repo
    rm -rf "$REPO" && mkdir -p "$REPO" && cp -r "$IN/er" "$IN/utils" "$REPO/" || die "copy failed"
    tar -xzf "$SRC_TGZ" -C "$REPO/er" || die "could not unpack the new src"
    ln -s "$IN/dataset" "$REPO/dataset"
    cd "$REPO/er" || exit 1
    mkdir -p logs work/model work/emb work/cand
    # ---- Python 3.13 venv: CUDA torch for this driver, pinned packages, xgboost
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
import sys, torch, lightgbm, sklearn, xgboost
print('python', sys.version.split()[0], '| torch', torch.__version__, '| lightgbm', lightgbm.__version__,
      '| scikit-learn', sklearn.__version__, '| xgboost', xgboost.__version__, '| GPUs', torch.cuda.device_count())
assert lightgbm.__version__ == '4.7.0' and sklearn.__version__ == '1.9.1' and torch.cuda.is_available()
" || die "environment check failed"
    export ER_DATA=../dataset ER_WORK=work ER_OUT=output
    cp artifacts/maps.json work/ && cp artifacts/model/* work/model/ || die "could not restore artifacts"
fi
mkdir -p logs
export PYTHONUNBUFFERED=1 ER_MIN_SWAP=60 ER_TOPK_FWD=${ER_TOPK_FWD:-10} ER_EMB_TOPK_FWD=${ER_EMB_TOPK_FWD:-6}
OUTS=$(dirname "$ER_OUT")
validate() { python ../utils/validate_submission.py -m "$1/matching_results.tsv" -c "$1/candidate_pairs.tsv" -t "$ER_DATA/test" --check-ids; }
mark setup "OK (candidate lists: blocking $ER_TOPK_FWD, embeddings $ER_EMB_TOPK_FWD)"

# ---- prepare + normalize (cleaning unchanged, so the embeddings of er-embed-job stay valid)
run 01_prepare python -m src.run prepare || die "prepare failed"
if [ "$SMOKE" = 0 ]; then
    grep -q "sample: S1=330,664 (lockbox=49,424) pool=1,545,689" logs/01_prepare.log || die "train sample differs"
fi
run 03_norm_train python -m src.run normalize --split train || die "normalize train failed"
run 03_norm_test python -m src.run normalize --split test || die "normalize test failed"

# ---- embeddings: reuse the encodings, redo the shortlist search with the longer list (GPU)
if [ -n "$EMB_IN" ]; then
    ln -sf "$EMB_IN"/emb/*.npy work/emb/ || die "linking embeddings failed"
    python - <<'EOF' || die "embeddings do not line up with the normalized records"
import sys, numpy as np, polars as pl
bad = 0
for split, cs in [("train", ["india", "us"]), ("test", ["france", "us", "india"])]:
    for c in cs:
        for r in ["s1", "pool"]:
            n = np.load(f"work/emb/{split}_{r}_{c}.npy", mmap_mode="r").shape[0]
            m = pl.scan_parquet(f"work/norm/{split}_{r}_{c}.parquet").select(pl.len()).collect().item()
            bad += n != m
print("  embeddings line up" if not bad else "  MISMATCH")
sys.exit(1 if bad else 0)
EOF
fi
if run 05_embed python -m src.run embed; then
    mark embeddings "OK (shortlist $ER_EMB_TOPK_FWD per source)"
elif [ -n "$EMB_IN" ]; then
    cp "$EMB_IN"/cand/emb_*.parquet work/cand/ || die "no embedding shortlist"
    mark embeddings "search failed - using er-embed-job's shortlist (4 per source)"
else
    die "embed failed"
fi

# ---- blocking + features (CPU)
run 04_block_train python -m src.run block --split train || die "block train failed"
for c in $(python -c "from src import io_utils as io; print(' '.join(io.countries('test')))"); do
    run 09_block_test_$c python -m src.run block --split test --country $c || die "block test $c failed"
done
run 06_feat_train python -m src.run features --split train || die "features train failed"
for c in $(python -c "from src import io_utils as io; print(' '.join(io.countries('test')))"); do
    run 11_feat_test_$c python -m src.run features --split test --country $c || die "features test $c failed"
done
mark features OK
run 06_recall python -m src.run recall

# ---- decoy model, stage 1 (always), cross-encoder, stage 2
run 20_shift python -m src.run shift && mark shift OK || mark shift "FAILED - stage 1 unweighted"
run 30_s1 python -m src.run s1 || die "stage 1 failed"
mark s1 OK
if run 40_ce_train python -m src.run ce_train && run 41_ce_score python -m src.run ce_score; then
    mark cross-encoder OK
else
    rm -f work/stack/ce_train.parquet work/stack/ce_test.parquet
    mark cross-encoder "FAILED - stage 2 without it"
fi
ST=""; [ $(( (SECONDS - T0) / 60 )) -gt ${ER_SELFTRAIN_UNTIL_MIN:-270} ] && ST="--no-selftrain"
run 50_s2 python -m src.run s2 $ST && mark s2 "OK${ST:+ (France self-training skipped: time)}" || mark s2 FAILED

# ---- validate + pack
for v in s1 s2 s2fr; do
    d=$OUTS/output_$v
    [ -f "$d/matching_results.tsv" ] || continue
    if run 60_validate_$v validate "$d"; then
        gzip -c "$d/matching_results.tsv" > "$OUT/${v}_matching_results.tsv.gz"
        mark "validate $v" PASS
    else
        mark "validate $v" FAILED
    fi
done
[ -f work/stack/candidate_pairs.tsv ] && gzip -c work/stack/candidate_pairs.tsv > "$OUT/candidate_pairs.tsv.gz"
cp work/stack/report.txt "$OUT/report.txt" 2>/dev/null
OUTS=$OUTS python - <<'EOF' 2>&1 | tee "$OUT/compare.txt"
import os, polars as pl
def rd(p):
    d = pl.read_csv(p, separator="\t", infer_schema=False, quote_char=None).fill_null("")
    d.columns = ["s1", "m"]
    return d.with_columns(pl.col("m").str.split(",")).explode("m").filter(pl.col("m") != "")
t1 = pl.read_parquet(os.path.join(os.environ.get("ER_WORK", "work"), "raw", "test_s1.parquet"), columns=["entity_id", "country_key"]).rename({"entity_id": "s1"})
v = {k: rd(f"{os.environ['OUTS']}/output_{k}/matching_results.tsv") for k in ["s1", "s2", "s2fr"]
     if os.path.exists(f"{os.environ['OUTS']}/output_{k}/matching_results.tsv")}
print("variant  matches  per S1  empty S1 share  | by country: matches per S1 / empty share")
for k, d in v.items():
    per = t1.join(d.group_by("s1").len("k"), on="s1", how="left").fill_null(0)
    by = per.group_by("country_key").agg(pl.col("k").mean().round(2).alias("mk"), (pl.col("k") == 0).mean().round(4).alias("e")).sort("country_key")
    print(f"{k:5s} {d.height:>10,}  {d.height / t1.height:.3f}  {(per['k'] == 0).mean():.4f}  |",
          "  ".join(f"{a}: {b} / {c}" for a, b, c in by.iter_rows()))
EOF
cp logs/*.log "$OUT/logs/" 2>/dev/null
cat "$OUT/status.txt"
ls -lh "$OUT"
say "DONE"
exit 0
