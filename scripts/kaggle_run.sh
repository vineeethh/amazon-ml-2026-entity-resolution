#!/usr/bin/env bash
# Kaggle GPU notebook (GPU T4 x2): steps 10-13 on the test split with the committed model,
# end to end in the foreground, then packs the results into /kaggle/working/er_results.tar.gz.
# Called from the notebook cell in KAGGLE_PROMPT.md; the repo may sit read-only in /kaggle/input.
# Never runs mine / train / tune or anything on the train split (continuation.md section 2).
set -uo pipefail
IN=${ER_IN:-$(cd "$(dirname "$0")/.." && pwd)}   # repo as found in /kaggle/input (or unzipped in /kaggle/tmp)
BASE=${ER_BASE:-/kaggle/tmp/er_run}              # large scratch disk: code copy, .venv, work/
OUT=/kaggle/working                              # saved as the notebook output (20 GB limit)
say() { echo "[kaggle $(date '+%T')] $*"; }
die() { echo "[kaggle] STOP: $*"; exit 1; }
mkdir -p "$BASE" "$OUT"

# ---- 0. machine -------------------------------------------------------------------------
say "machine checks (repo input: $IN)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    || die "no GPU: set Accelerator = GPU T4 x2 in the notebook settings"
drv=$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*" | grep -o "[0-9]*\.[0-9]*$")
ram=$(free -g | awk '/Mem:/ {print $2}')
disk=$(df -BG --output=avail "$BASE" | tail -1 | tr -dc 0-9)
echo "driver CUDA $drv, RAM ${ram} GB, free disk ${disk} GB at $BASE, $(nproc) vCPU"
[ "$disk" -ge 30 ] || die "only ${disk} GB free at $BASE; need 30+ (set ER_BASE to a bigger disk)"
[ "$ram" -ge 28 ] || say "WARNING: under 28 GB RAM; block/features for india may be killed"
command -v perl >/dev/null || die "perl missing"
[ -f "$IN/dataset/test/test_source1.tsv" ] && [ -f "$IN/dataset/train/train_source1.tsv" ] \
    || die "dataset/ not found in $IN"
[ -f "$IN/er/artifacts/model/lgb.txt" ] || die "er/artifacts/ not found in $IN"
curl -sf -m 30 -o /dev/null https://pypi.org/simple/pip/ || die "no internet: turn Internet ON in the notebook settings (needs a phone-verified account)"

# ---- 1. writable copy of the code; the data stays where it is ---------------------------
REPO=$BASE/repo
if [ ! -d "$REPO/er/src" ]; then
    mkdir -p "$REPO" && cp -r "$IN/er" "$IN/utils" "$REPO/" || die "copy of er/ utils/ failed"
fi
[ -e "$REPO/dataset" ] || ln -s "$IN/dataset" "$REPO/dataset"
cd "$REPO/er" || exit 1
if [ -n "${ER_BLOCK_CHUNK:-}" ]; then                # RAM fix for block (chunking only, same values)
    sed -i "s/^BLOCK_CHUNK = [0-9]*/BLOCK_CHUNK = $ER_BLOCK_CHUNK/" src/config.py
    grep "^BLOCK_CHUNK" src/config.py
fi
mkdir -p logs work/model

# ---- 2. Python 3.13 venv + pinned packages; torch built for this driver -----------------
export UV_CACHE_DIR=$BASE/uv-cache PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=0
if ! .venv/bin/python -c "import torch, polars, rapidfuzz, anyascii, sentence_transformers, sklearn, lightgbm" 2>/dev/null; then
    rm -rf .venv
    pip install -q uv || die "pip install uv failed"
    if ! uv venv -q .venv --python 3.13; then
        say "uv could not get Python 3.13; trying the system python"
        python3 -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' \
            || die "system python is not 3.11-3.14"
        python3 -m venv .venv || die "python -m venv failed"
    fi
    PYV=.venv/bin/python
    tv=""
    TAGS="cu130 cu129 cu128 cu126 cu124"
    nvidia-smi --query-gpu=name --format=csv,noheader | grep -q P100 && TAGS="cu126 cu124"   # newer builds drop Pascal
    for tag in $TAGS; do                                 # newest CUDA build the driver supports
        v=${tag#cu}; need="${v:0:2}.${v:2}"
        python3 -c "import sys; a, b = '$need', '$drv'; sys.exit(0 if tuple(map(int, a.split('.'))) <= tuple(map(int, b.split('.'))) else 1)" || continue
        say "installing torch==2.14.0 ($tag)"
        if uv pip install -q --python $PYV torch==2.14.0 --extra-index-url "https://download.pytorch.org/whl/$tag" >> logs/00_pip.log 2>&1; then
            tv=$tag; break
        fi
    done
    if [ -z "$tv" ]; then
        for tag in $TAGS; do
            v=${tag#cu}; need="${v:0:2}.${v:2}"
            python3 -c "import sys; a, b = '$need', '$drv'; sys.exit(0 if tuple(map(int, a.split('.'))) <= tuple(map(int, b.split('.'))) else 1)" || continue
            say "torch 2.14.0 not available for this driver; installing the newest torch for $tag"
            uv pip install -q --python $PYV torch --index-url "https://download.pytorch.org/whl/$tag" >> logs/00_pip.log 2>&1 && { tv=$tag; break; }
        done
    fi
    [ -n "$tv" ] || { tail -20 logs/00_pip.log; die "could not install a CUDA torch for driver CUDA $drv"; }
    grep -v -i "^torch==" requirements.txt > "$BASE/req_no_torch.txt"
    say "installing the other pinned packages"
    uv pip install -q --python $PYV -r "$BASE/req_no_torch.txt" >> logs/00_pip.log 2>&1 \
        || { tail -20 logs/00_pip.log; die "pip install of requirements failed (full log er/logs/00_pip.log)"; }
    rm -rf "$UV_CACHE_DIR"
fi
source .venv/bin/activate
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
    sys.exit('torch cannot use the GPU')
x = torch.randn(512, 384, device='cuda'); (x @ x.T).sum().item()
print('GPU:', torch.cuda.get_device_name(0), 'OK')
" || die "torch cannot use the GPU"

# ---- 3. environment (same settings as the Mac run; .env.sh without relying on it) -------
export ER_DATA=../dataset ER_WORK=work ER_OUT=output PYTHONUNBUFFERED=1 ER_MIN_SWAP=60
export ER_EMB_SCORE_GB=${ER_EMB_SCORE_GB_K:-2}       # T4 16 GB: 2 GB search blocks
echo "ER_DATA=$ER_DATA ER_WORK=$ER_WORK ER_MIN_SWAP=$ER_MIN_SWAP ER_EMB_SCORE_GB=$ER_EMB_SCORE_GB ER_EMB_BATCH=${ER_EMB_BATCH:-512} ER_FEAT_CHUNK=${ER_FEAT_CHUNK:-1000000}"

# ---- 4. committed results of steps 2, 7, 8 ----------------------------------------------
cp artifacts/maps.json work/ && cp artifacts/model/* work/model/ || die "could not restore artifacts"
say "restored work/maps.json and work/model/ from artifacts/"

# ---- ER_MODE=embed: only the GPU part (embeddings + embedding shortlist, train sample and test),
# ---- shipped back to a Mac that does features / training / predict itself ------------------
if [ "${ER_MODE:-full}" = "embed" ]; then
    say "embed mode: prepare, normalize (train sample + test), embed"
    python -m src.run prepare 2>&1 | tee logs/01_prepare.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "prepare failed"
    grep -q "sample: S1=330,664 (lockbox=49,424) pool=1,545,689" logs/01_prepare.log \
        || die "train sample differs from the Mac's (S1=330,664 pool=1,545,689)"
    for s in train test; do
        python -m src.run normalize --split $s 2>&1 | tee logs/03_norm_$s.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || die "normalize $s failed"
    done
    python -m src.run embed --split train 2>&1 | grep -v -E "^Batches|Loading weights" | tee logs/05_embed_train.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "embed train failed"
    for c in france us india; do
        python -m src.run embed --split test --country "$c" 2>&1 | grep -v -E "^Batches|Loading weights" | tee -a logs/10_embed_test.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || die "embed test $c failed"
    done
    python - <<'EOF' || die "embedding row counts do not match the normalized records"
import sys, numpy as np, polars as pl
bad = 0
for split, cs in [("train", ["india", "us"]), ("test", ["france", "us", "india"])]:
    for c in cs:
        for r in ["s1", "pool"]:
            n = np.load(f"work/emb/{split}_{r}_{c}.npy", mmap_mode="r").shape[0]
            m = pl.scan_parquet(f"work/norm/{split}_{r}_{c}.parquet").select(pl.len()).collect().item()
            print(f"  emb check {split:5s} {r:4s} {c:7s} {n:>10,} vs {m:>10,}", "OK" if n == m else "MISMATCH")
            bad += n != m
sys.exit(1 if bad else 0)
EOF
    mkdir -p "$OUT/emb" "$OUT/cand" "$OUT/logs"
    mv work/emb/*.npy "$OUT/emb/" && cp work/cand/emb_*.parquet "$OUT/cand/" && cp logs/*.log "$OUT/logs/" \
        || die "could not copy results to $OUT"
    (cd "$OUT" && sha256sum emb/*.npy cand/*.parquet > MANIFEST.sha256 && cat MANIFEST.sha256)
    du -sh "$OUT"
    say "DONE (embed mode): $OUT/emb, $OUT/cand, MANIFEST.sha256"
    exit 0
fi

# ---- 5. rebuild test-side inputs of steps 1, 3, 9 ---------------------------------------
if [ ! -f work/.rebuild_done ]; then
    say "step 1: prepare"
    python -m src.run prepare 2>&1 | tee logs/01_prepare.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "prepare failed"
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
    say "step 3: normalize --split test"
    python -m src.run normalize --split test 2>&1 | tee logs/03_norm_test.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "normalize failed"
    for want in "test s1 france: 259,452" "test s1 us: 663,106" "test s1 india: 809,986" \
                "test pool france: 1,434,993" "test pool us: 3,817,031" "test pool india: 4,717,565"; do
        grep -q "$want" logs/03_norm_test.log || die "normalize: expected '$want'"
    done
    say "step 9: block --split test, one country at a time"
    : > logs/09_block_test.log
    for c in france us india; do
        python -m src.run block --split test --country "$c" 2>&1 | tee -a logs/09_block_test.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || die "block $c failed (exit 137 = out of RAM)"
    done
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

# ---- 6. steps 10-13 in the foreground, with a progress line every 10 min ----------------
say "steps 10-13 start (about 2-3 h on a T4)"
( while sleep 600; do
    echo "[progress $(date '+%T')] $(ls work/emb 2>/dev/null | tr '\n' ' ')"
    for f in logs/10_embed_test.log logs/11_feat_test.log logs/12_predict.log logs/13_validate.log; do
        [ -f "$f" ] && tail -n 2 "$f" | sed "s|^|  $(basename "$f"): |"
    done
  done ) &
MON=$!
bash run_test_steps.sh 2>&1 | tee logs/run_test_steps.out
rc=${PIPESTATUS[0]}
kill "$MON" 2>/dev/null

if [ "$rc" -ne 0 ]; then
    tar -czf "$OUT/er_logs_failed.tar.gz" logs
    for f in logs/10_embed_test.log logs/11_feat_test.log logs/12_predict.log logs/13_validate.log; do
        [ -f "$f" ] && { echo "--- $f (last 25 lines)"; tail -n 25 "$f"; }
    done
    die "run_test_steps.sh failed (exit $rc); logs saved to $OUT/er_logs_failed.tar.gz"
fi

# ---- 7. gates + results into the notebook output -----------------------------------------
grep -q "CHECKS: PASS" logs/12_predict.log || die "no 'CHECKS: PASS' in logs/12_predict.log"
grep -q "PASS" logs/13_validate.log || die "no PASS in logs/13_validate.log"
for f in matching_results candidate_pairs; do
    n=$(python -c "import sys; print(sum(1 for _ in open(sys.argv[1], 'rb')) - 1)" "output/$f.tsv")
    echo "  output/$f.tsv: $n rows (want 1732544)"
    [ "$n" -eq 1732544 ] || die "output/$f.tsv should have 1,732,544 rows"
done
tar -czf "$OUT/er_results.tar.gz" output logs || die "tar failed"
(cd "$OUT" && sha256sum er_results.tar.gz | tee er_results.sha256)
cp logs/11_feat_test.log logs/12_predict.log logs/13_validate.log "$OUT/"
echo "--- summary"
grep -h "features test" logs/11_feat_test.log
grep -A 10 "predicted matches per S1" logs/12_predict.log
grep "CHECKS" logs/12_predict.log
tail -n 3 logs/13_validate.log
ls -lh "$OUT"
say "DONE: download er_results.tar.gz from the notebook output"
