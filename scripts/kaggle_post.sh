#!/usr/bin/env bash
# Kaggle CPU kernel: house-number veto on a finished round-3 run (scripts/post_eval.py), then the organizers'
# validator on the vetoed output. Inputs: the competition dataset + the round-3 kernel's output (kernel_sources).
# Writes /kaggle/working/post_report.txt and, if the validator passes, s2veto_matching_results.tsv.gz
# (candidate_pairs.tsv.gz of the run stays valid: the veto only removes matches).
# Env: ER_SRC_TGZ (src + requirements.txt + scripts/analysis_norm.py, post_eval.py, veto.py).
set -uo pipefail
OUT=/kaggle/working
BASE=/kaggle/tmp/er_post
REP=$OUT/post_report.txt
: > "$REP"
say() { echo "[post $(date '+%T')] $*" | tee -a "$REP"; }
die() { say "FAIL: $*"; exit 1; }
hit=$(find /kaggle/input -path "*test/test_source1.tsv" 2>/dev/null | head -1)
[ -n "$hit" ] || die "competition data not found"
DATA=$(dirname "$(dirname "$hit")")
RUN=$(dirname "$(find /kaggle/input -name p2_lock.parquet 2>/dev/null | head -1)")
[ -f "$RUN/s2_matching_results.tsv.gz" ] || die "round-3 run output (p2_lock.parquet, s2_matching_results.tsv.gz) not found"
MAPS=$(find /kaggle/input -path "*er/artifacts/maps.json" 2>/dev/null | head -1)
VAL=$(find /kaggle/input -path "*utils/validate_submission.py" 2>/dev/null | head -1)
say "data $DATA | run $RUN | maps ${MAPS:-none} | validator ${VAL:-none}"
rm -rf "$BASE" && mkdir -p "$BASE/code" "$BASE/work" "$BASE/res" && tar -xzf "${ER_SRC_TGZ:?}" -C "$BASE/code" || die "unpack"
[ -n "$MAPS" ] && cp "$MAPS" "$BASE/work/maps.json"
cd "$BASE/code" || exit 1
pip install -q uv > /dev/null 2>&1 || die "pip install uv"
uv venv -q .venv --python 3.13 > /dev/null 2>&1 || python3 -m venv .venv || die "venv"
grep -i -E "^(numpy|pandas|pyarrow|polars|rapidfuzz|anyascii|scikit-learn)==" requirements.txt > req_post.txt
uv pip install -q --python .venv/bin/python -r req_post.txt > pip.log 2>&1 || { tail -20 pip.log; die "pip install"; }
source .venv/bin/activate
export ER_WORK=$BASE/work PYTHONUNBUFFERED=1
python scripts/analysis_norm.py "$BASE/code" "$DATA" 2>&1 | grep -v Warning | tee -a "$REP"
[ "${PIPESTATUS[0]}" = 0 ] || die "normalize"
python scripts/post_eval.py "$BASE/code" "$RUN" "$BASE/work/slim" "$BASE/res" 2>&1 | tee -a "$REP"
[ "${PIPESTATUS[0]}" = 0 ] || die "post_eval"
gzip -dc "$RUN/candidate_pairs.tsv.gz" > "$BASE/res/candidate_pairs.tsv" || die "candidate_pairs"
python "$VAL" -m "$BASE/res/s2veto_matching_results.tsv" -c "$BASE/res/candidate_pairs.tsv" -t "$DATA/test" --check-ids 2>&1 | tee -a "$REP"
if [ "${PIPESTATUS[0]}" = 0 ]; then
    gzip -c "$BASE/res/s2veto_matching_results.tsv" > "$OUT/s2veto_matching_results.tsv.gz"
    say "validator PASS -> s2veto_matching_results.tsv.gz"
else
    die "validator"
fi
say "DONE"
