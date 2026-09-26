#!/usr/bin/env bash
# After steps 10-13 are DONE: check the gates, pack output/ + logs/ and copy them to S3.
# Run from the repo root:   bash scripts/collect_results.sh <bucket-name>
set -uo pipefail
B=${1:?usage: bash scripts/collect_results.sh <bucket-name>}
cd "$(dirname "$0")/../er" || exit 1
die() { echo "[collect] STOP: $*"; exit 1; }
grep -q "CHECKS: PASS" logs/12_predict.log || die "logs/12_predict.log has no 'CHECKS: PASS'"
grep -q "PASS" logs/13_validate.log || die "logs/13_validate.log has no PASS"
for f in matching_results candidate_pairs; do
    n=$(python3 -c "import sys; print(sum(1 for _ in open(sys.argv[1], 'rb')) - 1)" "output/$f.tsv")
    echo "  output/$f.tsv: $n rows (want 1732544)"
    [ "$n" -eq 1732544 ] || die "output/$f.tsv should have 1,732,544 rows"
done
echo "--- predict summary"; grep -A 10 "predicted matches per S1" logs/12_predict.log; grep "CHECKS" logs/12_predict.log
rm -f er_results.tar.gz
tar -czf er_results.tar.gz output logs || die "tar failed"
sha256sum er_results.tar.gz | tee er_results.sha256
ls -lh er_results.tar.gz
aws s3 cp er_results.tar.gz "s3://$B/er/er_results.tar.gz" || die "upload to s3://$B failed"
aws s3 cp er_results.sha256 "s3://$B/er/er_results.sha256"
aws s3 ls "s3://$B/er/"
echo "[collect] done: s3://$B/er/er_results.tar.gz"
