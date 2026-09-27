#!/usr/bin/env bash
# Kaggle CPU kernel: measure the real test decoys (scripts/analysis_decoys.py) on the er-test-bundle data, with the
# pipeline's own cleaning (scripts/analysis_norm.py + er/src/normalize.py + er/artifacts/maps.json).
# Env: ER_SRC_TGZ (src + requirements.txt + scripts/analysis_*.py). Writes /kaggle/working/decoy_report.txt.
set -uo pipefail
OUT=/kaggle/working
BASE=/kaggle/tmp/er_ana
REP=$OUT/decoy_report.txt
: > "$REP"
say() { echo "[ana $(date '+%T')] $*" | tee -a "$REP"; }
die() { say "FAIL: $*"; exit 1; }
hit=$(find /kaggle/input -path "*test/test_source1.tsv" 2>/dev/null | head -1)
[ -n "$hit" ] || die "competition data not found"
DATA=$(dirname "$(dirname "$hit")")
MAPS=$(find /kaggle/input -path "*er/artifacts/maps.json" 2>/dev/null | head -1)
say "data $DATA | maps ${MAPS:-none}"
rm -rf "$BASE" && mkdir -p "$BASE/code" "$BASE/work" && tar -xzf "${ER_SRC_TGZ:?}" -C "$BASE/code" || die "unpack"
[ -n "$MAPS" ] && cp "$MAPS" "$BASE/work/maps.json"
cd "$BASE/code" || exit 1
pip install -q uv > /dev/null 2>&1 || die "pip install uv"
uv venv -q .venv --python 3.13 > /dev/null 2>&1 || python3 -m venv .venv || die "venv"
grep -i -E "^(numpy|pandas|pyarrow|polars|rapidfuzz|anyascii|scikit-learn)==" requirements.txt > req_ana.txt
uv pip install -q --python .venv/bin/python -r req_ana.txt > pip.log 2>&1 || { tail -20 pip.log; die "pip install"; }
source .venv/bin/activate
export ER_WORK=$BASE/work PYTHONUNBUFFERED=1
python scripts/analysis_norm.py "$BASE/code" "$DATA" 2>&1 | tee -a "$REP"
[ "${PIPESTATUS[0]}" = 0 ] || die "normalize"
python scripts/analysis_decoys.py 2>&1 | tee -a "$REP"
[ "${PIPESTATUS[0]}" = 0 ] || die "analysis"
say "DONE"
