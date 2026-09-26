#!/usr/bin/env bash
# Kaggle CPU notebook: retraining with the test-decoy fix (steps 4-8) and steps 11-13 (features,
# predict, validate), on top of the embeddings made by the er-embed-job notebook. Three outputs:
#   v0  original model and rule         (should reproduce the first submission: sanity check)
#   v1  original model, p / d(x)        (decoy correction only, src/shift.py)
#   v2  retrained model2                (new decoy features + test-like weights on non-matches)
# Each variant runs on its own: one failing does not stop the others. If the new feature code
# fails, the original code is used and only v0 is made.
# Env: ER_IN (repo from the er-test-bundle dataset, read-only), ER_EMB_IN (er-embed-job output),
#      ER_SRC_TGZ (new er/src + requirements.txt). Writes small files only to /kaggle/working.
set -uo pipefail
IN=${ER_IN:?}; EMB_IN=${ER_EMB_IN:?}; SRC_TGZ=${ER_SRC_TGZ:?}
BASE=${ER_BASE:-/kaggle/tmp/er_improve}
OUT=/kaggle/working
say() { echo "[improve $(date '+%T')] $*"; }
die() { echo "[improve] STOP: $*" | tee -a "$OUT/status.txt"; exit 1; }
mark() { echo "$1: $2" | tee -a "$OUT/status.txt"; }
mkdir -p "$BASE" "$OUT/logs"
: > "$OUT/status.txt"

# ---- 0. machine (CPU only) -------------------------------------------------------------
ram=$(free -g | awk '/Mem:/ {print $2}')
disk=$(df -BG --output=avail "$BASE" | tail -1 | tr -dc 0-9)
say "RAM ${ram} GB, free disk ${disk} GB, $(nproc) vCPU; repo $IN; embeddings $EMB_IN"
[ "$disk" -ge 25 ] || die "only ${disk} GB free at $BASE"
curl -sf -m 30 -o /dev/null https://pypi.org/simple/pip/ || die "no internet (needed for pip)"
[ -f "$EMB_IN/MANIFEST.sha256" ] || die "er-embed-job output not found at $EMB_IN"

# ---- 1. code: repo copy + the new src; data stays in /kaggle/input ------------------------
REPO=$BASE/repo
rm -rf "$REPO" && mkdir -p "$REPO" && cp -r "$IN/er" "$IN/utils" "$REPO/" || die "copy failed"
cp -r "$REPO/er/src" "$BASE/src_original"
tar -xzf "$SRC_TGZ" -C "$REPO/er" || die "could not unpack the new src"
ln -s "$IN/dataset" "$REPO/dataset"
cd "$REPO/er" || exit 1
mkdir -p logs work/model work/model2 work/emb work/cand

run() {   # run <log name> <command...>: log to logs/ and /kaggle/working/logs, keep going on failure
    local name=$1 log=logs/$1.log; shift
    say "start $name :: $*"
    local t0=$SECONDS
    "$@" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    cp "$log" "$OUT/logs/" 2>/dev/null
    echo "  ($(( (SECONDS - t0) / 60 )) min, exit $rc)" | tee -a "$log" "$OUT/logs/$(basename "$log")" >/dev/null
    return "$rc"
}
validate() { python ../utils/validate_submission.py -m "$1/matching_results.tsv" -c "$1/candidate_pairs.tsv" -t ../dataset/test --check-ids; }

# ---- 2. Python 3.13 + pinned packages; no torch (no GPU step here) -------------------------
export UV_CACHE_DIR=$BASE/uv-cache PIP_NO_CACHE_DIR=1
pip install -q uv || die "pip install uv failed"
uv venv -q .venv --python 3.13 || python3 -m venv .venv || die "no venv"
grep -v -i -E "^(torch|sentence-transformers|transformers)==" requirements.txt > "$BASE/req_cpu.txt"
uv pip install -q --python .venv/bin/python -r "$BASE/req_cpu.txt" > logs/00_pip.log 2>&1 \
    || { tail -20 logs/00_pip.log; die "pip install failed"; }
source .venv/bin/activate
python -c "
import sys, lightgbm, sklearn
print('python', sys.version.split()[0], '| lightgbm', lightgbm.__version__, '| scikit-learn', sklearn.__version__)
assert lightgbm.__version__ == '4.7.0' and sklearn.__version__ == '1.9.1'
" || die "wrong lightgbm / scikit-learn version"
export ER_DATA=../dataset ER_WORK=work ER_OUT=output PYTHONUNBUFFERED=1 ER_MIN_SWAP=60
cp artifacts/maps.json work/ && cp artifacts/model/* work/model/ && cp artifacts/model/decision.json work/model2/ \
    || die "could not restore artifacts"
mark setup OK

# ---- 3. prepare + normalize (train sample and test) --------------------------------------
run 01_prepare python -m src.run prepare || die "prepare failed"
grep -q "sample: S1=330,664 (lockbox=49,424) pool=1,545,689" logs/01_prepare.log || die "train sample differs"
run 03_norm_train python -m src.run normalize --split train || die "normalize train failed"
run 03_norm_test python -m src.run normalize --split test || die "normalize test failed"

# ---- 4. embeddings + embedding shortlist from er-embed-job (linked, not copied) -----------
ln -sf "$EMB_IN"/emb/*.npy work/emb/ && cp "$EMB_IN"/cand/emb_*.parquet work/cand/ || die "linking embeddings failed"
python - <<'EOF' || die "embeddings do not line up with the normalized records"
import sys, numpy as np, polars as pl
bad = 0
for split, cs in [("train", ["india", "us"]), ("test", ["france", "us", "india"])]:
    for c in cs:
        for r in ["s1", "pool"]:
            n = np.load(f"work/emb/{split}_{r}_{c}.npy", mmap_mode="r").shape[0]
            ids = pl.read_parquet(f"work/norm/{split}_{r}_{c}.parquet", columns=["entity_id"])["entity_id"]
            bad += n != len(ids)
        e = pl.read_parquet(f"work/cand/emb_{split}_{c}.parquet").sample(20000, seed=1)
        s1 = pl.read_parquet(f"work/norm/{split}_s1_{c}.parquet", columns=["entity_id"])["entity_id"]
        pool = pl.read_parquet(f"work/norm/{split}_pool_{c}.parquet", columns=["entity_id"])["entity_id"]
        ok = (s1.gather(e["qi"]) == e["s1_id"]).all() and (pool.gather(e["pi"]) == e["cand_id"]).all()
        print(f"  emb check {split:5s} {c:7s} rows and ids", "OK" if ok else "MISMATCH")
        bad += not ok
sys.exit(1 if bad else 0)
EOF
mark embeddings OK

# ---- 5. blocking (steps 4 and 9) ---------------------------------------------------------
run 04_block_train python -m src.run block --split train || die "block train failed"
for c in france us india; do
    run 09_block_test_$c python -m src.run block --split test --country $c || die "block test $c failed"
done

# ---- 6. pair features (steps 6 and 11); original code as fallback -------------------------
features_all() {
    run 06_feat_train python -m src.run features --split train || return 1
    for c in france us india; do
        run 11_feat_test_$c python -m src.run features --split test --country $c || return 1
    done
}
NEWFEAT=1
if features_all; then
    mark features "OK (new decoy features)"
else
    NEWFEAT=0
    mark features "NEW CODE FAILED - using the original code, v0 only"
    rm -rf src && cp -r "$BASE/src_original" src
    features_all || die "features failed with the original code too"
fi
run 06_recall python -m src.run recall

# ---- 7. decoy correction: train-vs-test classifier ---------------------------------------
SHIFT=0
if [ $NEWFEAT = 1 ] && run 20_shift python -m src.run shift; then SHIFT=1; mark shift OK; else mark shift "FAILED or skipped"; fi

# ---- 8. original model: v1 (p / d) and v0 (as submitted), one scoring pass ----------------
if [ $SHIFT = 1 ]; then
    if run 21_predict_v1 env ER_OUT=output_v1 python -m src.run predict --shift && run 21_validate_v1 validate output_v1
    then mark v1 OK; else mark v1 FAILED; fi
fi
if run 22_predict_v0 env ER_OUT=output_v0 python -m src.run predict && run 22_validate_v0 validate output_v0
then mark v0 OK; else mark v0 FAILED; fi

# ---- 9. v2: retrain (steps 7-8) with the new features and weights, then predict ------------
if [ $NEWFEAT = 1 ]; then
    W=""; [ $SHIFT = 1 ] && W="--shift"
    if run 30_train_v2 env ER_MODEL_DIR=model2 python -m src.run train $W \
       && run 31_tune_v2 env ER_MODEL_DIR=model2 python -m src.run tune --fix-rule \
       && run 32_predict_v2 env ER_MODEL_DIR=model2 ER_OUT=output_v2 python -m src.run predict \
       && run 33_validate_v2 validate output_v2
    then mark v2 "OK${W:+ (with decoy weights)}"; else mark v2 FAILED; fi
fi

# ---- 10. small outputs -----------------------------------------------------------------
say "packing"
for v in v0 v1 v2; do
    f=output_$v/matching_results.tsv
    if [ -f "$f" ] && grep -q "CHECKS: PASS" logs/*predict_$v.log 2>/dev/null; then
        gzip -c "$f" > "$OUT/${v}_matching_results.tsv.gz"
    fi
done
for v in v2 v1 v0; do
    if [ -f "output_$v/candidate_pairs.tsv" ]; then gzip -c "output_$v/candidate_pairs.tsv" > "$OUT/candidate_pairs.tsv.gz"; break; fi
done
python - <<'EOF' 2>&1 | tee "$OUT/compare.txt"
import os, polars as pl
def rd(p):
    d = pl.read_csv(p, separator="\t", infer_schema=False, quote_char=None).fill_null("")
    d.columns = ["s1", "m"]
    return d.with_columns(pl.col("m").str.split(",")).explode("m").filter(pl.col("m") != "")
t1 = pl.read_parquet("work/raw/test_s1.parquet", columns=["entity_id", "country_key"]).rename({"entity_id": "s1"})
v = {k: rd(f"output_{k}/matching_results.tsv") for k in ["v0", "v1", "v2"] if os.path.exists(f"output_{k}/matching_results.tsv")}
print("variant  matches  per S1  empty S1 share  | by country: matches per S1, empty share")
for k, d in v.items():
    per = t1.join(d.group_by("s1").len("k"), on="s1", how="left").fill_null(0)
    by = per.group_by("country_key").agg(pl.col("k").mean().round(2).alias("mean_k"),
                                         (pl.col("k") == 0).mean().round(4).alias("empty")).sort("country_key")
    print(f"{k}  {d.height:>10,}  {d.height / t1.height:.3f}  {(per['k'] == 0).mean():.4f}  |",
          "  ".join(f"{a}: {b} / {c}" for a, b, c in by.iter_rows()))
if "v0" in v:
    for k in [x for x in v if x != "v0"]:
        a, b = v["v0"], v[k]
        print(f"{k} vs v0: removed {a.join(b, on=['s1', 'm'], how='anti').height:,} matches, "
              f"added {b.join(a, on=['s1', 'm'], how='anti').height:,}")
EOF
cp logs/*.log "$OUT/logs/" 2>/dev/null
cat "$OUT/status.txt"
ls -lh "$OUT"
# exit 0 either way so Kaggle keeps the output; status.txt says which variants worked
if [ -f "$OUT/v1_matching_results.tsv.gz" ] || [ -f "$OUT/v2_matching_results.tsv.gz" ]; then
    say "DONE"
else
    say "FINISHED WITHOUT AN IMPROVED VARIANT - see status.txt"
fi
exit 0
