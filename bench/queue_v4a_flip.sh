#!/bin/bash
# After queue_router: if cal4c beat v4b-cal4a by >= 0.003 assistant KL, flip v4a-cal4a too (v4a-cal4c) + eval6.
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
until grep -q ROUTER_DONE logs/queue_router.log; do
  pgrep -f 'queue_router.sh|queue_cal4c.sh' >/dev/null || { echo "router/cal4c queue stopped early"; break; }
  sleep 30
done
grep -q QUEUE4C_DONE logs/queue_cal4c.log || { echo "queue_cal4c did not finish"; exit 1; }
O=~/bcq/eval6
akl() { grep '^| All assistant tokens' $O/$1.report.md | cut -d'|' -f6 | tr -d ' '; }
a=$(akl v4b_cal4a); c=$(akl v4b_cal4c)
if ! python3 -c "import sys; sys.exit(0 if $a - $c >= 0.003 else 1)"; then echo "cal4c $c vs cal4a $a: gain < 0.003, no v4a flip"; exit 0; fi
echo "=== $(date +%T) cal4c $c vs cal4a $a: flipping v4a-cal4a"
.venv/bin/python code/bcq_quant.py --work ~/bcq/work-cal4a flip --qdir alloc_v4a_cal4a-v4 --tag flip > logs/v4a_cal4c_flip.log 2>&1; tail -1 logs/v4a_cal4c_flip.log
.venv/bin/python code/bcq_eval6.py --tokens work/eval6.tokens.bin --ref work/eval6.ref.bin --out $O/v4a_cal4c.kl \
  --qdir ~/bcq/work-cal4a/q_alloc_v4a_cal4a-v4_flip 2>&1 | tail -1
python3 $O/report.py $O/eval6.meta.json work/eval6.ref.bin $O/v4a_cal4c.kl work/eval6.tokens.bin > $O/v4a_cal4c.report.md
echo "=== $(date +%T) V4A_FLIP_DONE assistant KL $(akl v4a_cal4c)"
