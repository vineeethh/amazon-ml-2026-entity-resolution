#!/usr/bin/env bash
# Kaggle CPU kernel: end-to-end smoke test of er/src on mock data generated in the kernel (no dataset, no GPU).
# Runs every CPU stage from prepare to stage 2 (embed and cross-encoder need a GPU and are skipped) and checks
# that decoys, the name-word features, the sibling features and the stage-2 files come out right.
# Env: ER_SRC_TGZ (er/src + requirements.txt + scripts/smoke_mock.py). Writes /kaggle/working/smoke_report.txt.
set -uo pipefail
OUT=/kaggle/working
BASE=/kaggle/tmp/er_smoke
REP=$OUT/smoke_report.txt
: > "$REP"
say() { echo "[smoke $(date '+%T')] $*" | tee -a "$REP"; }
die() { say "FAIL: $*"; exit 1; }
rm -rf "$BASE" && mkdir -p "$BASE/code" && tar -xzf "${ER_SRC_TGZ:?}" -C "$BASE/code" || die "unpack"
cd "$BASE/code" || exit 1
pip install -q uv > /dev/null 2>&1 || die "pip install uv"
uv venv -q .venv --python 3.13 > /dev/null 2>&1 || python3 -m venv .venv || die "venv"
grep -v -i -E "^(torch|sentence-transformers|transformers)==" requirements.txt > req_cpu.txt
uv pip install -q --python .venv/bin/python -r req_cpu.txt > pip.log 2>&1 || { tail -20 pip.log; die "pip install"; }
source .venv/bin/activate
python -c "import polars, lightgbm, xgboost, sklearn; print('polars', polars.__version__, 'lightgbm', lightgbm.__version__, 'xgboost', xgboost.__version__)" | tee -a "$REP"
# real mode (competition data attached): 3% of train S1 + 3% of test, the committed maps and old model;
# mock mode: generated data. Real mode exercises the data's edge cases (native scripts, odd numbers, France).
hit=$(find /kaggle/input -path "*test/test_source1.tsv" 2>/dev/null | head -1)
if [ -n "$hit" ]; then
    MODE=real; DATA=$(dirname "$(dirname "$hit")"); FRAC=${ER_SMOKE_FRAC:-0.02}
    ART=$(dirname "$(find /kaggle/input -path "*er/artifacts/maps.json" | head -1)")
    mkdir -p "$BASE/work/model" && cp "$ART/maps.json" "$BASE/work/" && cp "$ART"/model/* "$BASE/work/model/" || die "artifacts"
else
    MODE=mock; DATA=$BASE/dataset; FRAC=0.6
    python scripts/smoke_mock.py "$DATA" | tee -a "$REP"
fi
say "mode $MODE, data $DATA, train fraction $FRAC"
export ER_DATA=$DATA ER_WORK=$BASE/work ER_OUT=$BASE/output ER_TRAIN_FRAC=$FRAC ER_JOBS=4 ER_XGB_DEVICE=cpu PYTHONUNBUFFERED=1
mkdir -p "$BASE/work/model" logs
st() {
    local log=logs/$(echo "$*" | tr ' -' '__').log
    python -m src.run "$@" > "$log" 2>&1 || { tail -40 "$log" | tee -a "$REP"; die "stage: $*"; }
    say "ok  $*  ($(grep -o 'done in [0-9]*s' "$log" | tail -1))"
}
st prepare
if [ "$MODE" = real ]; then     # keep a random 3% of every test file (the checks then use the same subset)
    python - <<EOF || die "test subsample"
import polars as pl
from src import io_utils as io
for s in ("s1", "s2", "s3"):
    p = io.raw_path("test", s)
    d = pl.read_parquet(p)
    d = d.sample(fraction=$FRAC, seed=3)
    d.write_parquet(p)
    print(f"  test {s}: kept {d.height:,}")
EOF
fi
st normalize --split train
st normalize --split test
st block --split train
st block --split test
st features --split train
st features --split test
if [ "$MODE" = mock ]; then st train; st tune; fi
st shift
st s1
st s2
python - <<'EOF' 2>&1 | tee -a "$REP"
import json, os, sys
import polars as pl
W = os.environ["ER_WORK"]
bad = []
f = pl.concat([pl.read_parquet(f"{W}/feat/train_{c}.parquet") for c in ("india", "us")], how="diagonal_relaxed")
t = pl.concat([pl.read_parquet(f"{W}/feat/test_{c}.parquet", columns=["nm_add_lf", "nm_swap_sim", "cfn"])
               for c in ("france", "india", "us") if os.path.exists(f"{W}/feat/test_{c}.parquet")])
print("test pairs:", t.height, "| nm_add_lf mean", t["nm_add_lf"].drop_nans().mean(),
      "| nm_swap_sim mean", t["nm_swap_sim"].drop_nans().mean(), "| cfn non-null", t["cfn"].drop_nans().len())
k = f.with_columns(pl.when(pl.col("cand_id").str.contains("DECOY")).then(pl.lit("decoy"))
                   .when(pl.col("label") == 1).then(pl.lit("match")).otherwise(pl.lit("other non-match")).alias("kind"))
print("REAL-DATA separation of the new name features (mean over pairs where defined):")
print(k.group_by("kind").agg(pl.len().alias("pairs"), pl.col("nm_add_lf").drop_nans().mean().round(2).alias("add_lf"),
                             pl.col("nm_drop_lf").drop_nans().mean().round(2).alias("drop_lf"),
                             pl.col("nm_swap_sim").drop_nans().mean().round(1).alias("swap_sim"),
                             (pl.col("first_sdiff").is_between(1, 25)).mean().round(3).alias("num_up_1_25")).sort("kind"))
from src import config as C
need = ["nm_add_lf", "nm_drop_lf", "nm_swap_sim", "cfn", "first_kset"]
miss = [c for c in need if c not in f.columns]
bad += [f"feature columns missing: {miss}"] if miss else []
d = f.filter(pl.col("cand_id").str.contains("DECOY"))
print(f"train: {f.height:,} pairs, synthetic decoy pairs {d.height:,} (ER_DECOY_RATE {C.DECOY_RATE})")
bad += ["no decoy pairs although decoys are on"] if C.DECOY_RATE > 0 and d.height == 0 else []
bad += ["a decoy pair is labelled a match"] if d.height and d["label"].max() != 0 else []
if "first_kset" in f.columns:
    print("REAL-DATA first_kset (house number = S1's + a decoy shift) by label:",
          f.group_by("label").agg((pl.col("first_kset") == 1).sum().alias("kset_pairs"), pl.len().alias("pairs")).sort("label").rows())
for c in ["nm_add_lf", "nm_drop_lf", "nm_swap_sim"]:
    s = f[c]
    print(f"  {c}: non-null {s.drop_nans().drop_nulls().len():,}/{f.height:,}  mean {s.drop_nans().mean()}")
p = f.group_by("label").agg(pl.col("nm_add_lf").drop_nans().mean().alias("add_lf"), pl.col("nm_swap_sim").drop_nans().mean().alias("swap_sim"))
print("  by label:", p.sort("label").rows())
for n in ["p2_test", "p2_lock", "p2_dev"]:
    x = pl.read_parquet(f"{W}/stack/{n}.parquet")
    print(f"  {n}: {x.height:,} rows {x.columns}")
rule = json.load(open(f"{W}/stack/rule_s2.json"))
sib = [c for c in ["g_up_of_strong", "g_down_of_strong", "g_strong_same_name_num"] if c not in rule["features"]]
bad += [f"stage-2 features missing: {sib}"] if sib else []
print("  stage-2 rule:", rule["rule"], "| features:", len(rule["features"]))
print("RESULT:", "PASS" if not bad else "FAIL -> " + "; ".join(bad))
sys.exit(1 if bad else 0)
EOF
[ "${PIPESTATUS[0]}" = 0 ] || die "checks"
say "stage-2 report:"; grep -E "LOCKBOX|old model|stage 1, |india:|us:|test " "$ER_WORK/stack/report.txt" | tee -a "$REP"
grep -h "CHECKS" logs/s1.log logs/s2.log | tee -a "$REP"
say "ALL PASSED"
