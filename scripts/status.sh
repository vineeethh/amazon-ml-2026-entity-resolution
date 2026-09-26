#!/usr/bin/env bash
# One-screen progress report for steps 10-13 started by sagemaker_setup_and_run.sh.
# Run from the repo root:   bash scripts/status.sh
cd "$(dirname "$0")/../er" || exit 1
pid=$(cat logs/run_test_steps.pid 2>/dev/null || true)
if grep -q "steps 10-13 finished" logs/run_test_steps.out 2>/dev/null; then state="DONE"
elif [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then state="RUNNING (pid $pid)"
else state="STOPPED - FAILED (read the log tails below)"; fi
echo "=== STATUS: $state   $(date '+%F %T')"
echo "--- run_test_steps.out (last 12 lines)"
tail -n 12 logs/run_test_steps.out 2>/dev/null
for f in logs/10_embed_test.log logs/11_feat_test.log logs/12_predict.log logs/13_validate.log; do
    [ -f "$f" ] && { echo "--- $f (last 8 lines)"; tail -n 8 "$f"; }
done
echo "--- encodings finished so far"
ls -1 work/emb/ 2>/dev/null | sed 's/^/  /'
echo "--- machine"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  GPU util, mem used, mem total: /'
free -g | awk '/Mem:/ {print "  RAM used/total GB: " $3 "/" $2}'
df -h . | tail -1 | awk '{print "  disk free: " $4}'
echo "--- problems (empty is good)"
grep -h -i -E "traceback|error|killed|disagrees|mismatch|FAIL|=== exit [1-9]" \
    logs/run_test_steps.out logs/1[0-3]_*.log 2>/dev/null | tail -n 10
