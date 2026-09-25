#!/usr/bin/env bash
# Steps 10-13 of README section 3 on the test split, in order, stopping at the first failure.
# Run from er/ after `source .env.sh`:   bash run_test_steps.sh
# Safe to rerun: finished encodings (work/emb/*.npy) are reused; every other step overwrites.
# Works on macOS (Apple GPU) and Linux (CUDA, e.g. SageMaker).
set -u
mkdir -p logs

AWAKE=""                                                   # macOS: keep the Mac from sleeping
command -v caffeinate >/dev/null 2>&1 && AWAKE="caffeinate -dims"
TIMER=""                                                   # time + peak RAM: BSD -l, GNU -v
if /usr/bin/time -l true >/dev/null 2>&1; then TIMER="/usr/bin/time -l"
elif /usr/bin/time -v true >/dev/null 2>&1; then TIMER="/usr/bin/time -v"; fi

run() {   # run <log> <command...>: keeps the log free of progress bars, records time and peak RAM
    local log=$1; shift
    echo "=== $(date '+%F %T') $*" | tee -a "$log"
    $TIMER $AWAKE "$@" 2>&1 | perl -pe 'BEGIN { $| = 1 } s/\r/\n/g' \
        | grep --line-buffered -v -E "^Batches|^Loading weights|^ *$" >> "$log"
    local rc=${PIPESTATUS[0]}
    echo "=== exit $rc $(date '+%F %T')" | tee -a "$log"
    return "$rc"
}

# step 10: embeddings + embedding shortlist, one country at a time
for c in france us india; do
    run logs/10_embed_test.log python -m src.run embed --split test --country "$c" || exit 1
done
python - <<'EOF' || exit 1
import sys
import numpy as np, polars as pl
bad = 0
for c in ["france", "us", "india"]:
    for r in ["s1", "pool"]:
        n = np.load(f"work/emb/test_{r}_{c}.npy", mmap_mode="r").shape[0]
        m = pl.scan_parquet(f"work/norm/test_{r}_{c}.parquet").select(pl.len()).collect().item()
        print(f"  emb check {r:4s} {c:7s} {n:>10,} vs {m:>10,}", "OK" if n == m else "MISMATCH")
        bad += n != m
sys.exit(1 if bad else 0)
EOF

# step 11: candidate union + pair features
for c in france us india; do
    run logs/11_feat_test.log python -m src.run features --split test --country "$c" || exit 1
done

# step 12: score, decide, write output/*.tsv, internal checks
run logs/12_predict.log python -m src.run predict || exit 1
grep -q "CHECKS: PASS" logs/12_predict.log || { echo "step 12: CHECKS did not pass, see logs/12_predict.log"; exit 1; }

# step 13: organizers' validator
run logs/13_validate.log python ../utils/validate_submission.py -m output/matching_results.tsv \
    -c output/candidate_pairs.tsv -t ../dataset/test --check-ids || exit 1
echo "steps 10-13 finished; check logs/12_predict.log and logs/13_validate.log"
