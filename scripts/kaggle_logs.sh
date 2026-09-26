#!/usr/bin/env bash
# Readable tail of a Kaggle kernel's log with the Kaggle CLI: follows a running kernel for N seconds
# (the CLI streams it), or prints the finished log (the CLI returns JSON, decoded here).
# usage: bash scripts/kaggle_logs.sh <owner/kernel> [seconds=60] [lines=40]
set -uo pipefail
K=${1:?usage: bash scripts/kaggle_logs.sh <owner/kernel> [seconds] [lines]}; S=${2:-60}; N=${3:-40}
tmp=$(mktemp "${TMPDIR:-/tmp}/klog.XXXXXX")
st=$(kaggle kernels status "$K" 2>&1)
if echo "$st" | grep -q RUNNING; then
    kaggle kernels logs -f "$K" > "$tmp" 2>&1 &
    p=$!; sleep "$S"; kill "$p" 2>/dev/null; wait "$p" 2>/dev/null
else
    kaggle kernels logs "$K" > "$tmp" 2>&1
fi
python3 - "$tmp" "$N" <<'EOF'
import json, re, sys
raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
parts = [json.loads('"' + m + '"') for m in re.findall(r'"data":"((?:[^"\\]|\\.)*)"', raw)]
text = "".join(parts) if parts else raw
lines = [l for l in text.replace("\r", "\n").split("\n") if l.strip() and not l.lstrip().startswith(("Batches", "Loading weights"))]
print("\n".join(lines[-int(sys.argv[2]):]))
EOF
echo "--- $st"
rm -f "$tmp"
