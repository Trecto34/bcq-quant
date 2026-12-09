#!/bin/bash
# After queue_cal4c: router drift (top-8 Jaccard per layer) of the best v4b cal4 checkpoint vs BF16.
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
until grep -q QUEUE4C_DONE logs/queue_cal4c.log; do
  pgrep -f queue_cal4c.sh >/dev/null || { echo "queue_cal4c.sh stopped without QUEUE4C_DONE"; exit 1; }
  sleep 30
done
O=~/bcq/eval6
akl() { grep '^| All assistant tokens' $O/$1.report.md | cut -d'|' -f6 | tr -d ' '; }
base=$(grep -o -- '-> base [^ ]*' logs/queue_cal4c.log | cut -d' ' -f3)
basekl=$( [ "$base" = alloc_v4b_cal4a-v4 ] && akl v4b_cal4a || akl v4b_cal4a_pooled )
q=work-cal4a/q_$base
python3 -c "import sys; sys.exit(0 if $(akl v4b_cal4c) < $basekl else 1)" && q=${q}_flip
echo "=== $(date +%T) router drift on $q"
.venv/bin/python bench/router_drift.py --tokens work/eval6.tokens.bin --meta eval6/eval6.meta.json \
  --qdir $q --chunk-step 4 --out eval6/router_drift.json 2>&1 | grep 'router L'
echo "=== $(date +%T) ROUTER_DONE"
