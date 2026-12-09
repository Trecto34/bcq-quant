#!/bin/bash
# After the pooled control: pick the eval6 winner (assistant-only KL) of cal4a / cal4a_pooled, run P5b flip
# (cal4c, down_proj) on it + eval6, then v4a-cal4a (2.67 bpw) with the winning allocator + eval6.
# Log: ~/bcq/logs/queue_cal4c.log
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
PY=.venv/bin/python
W="--work $HOME/bcq/work-cal4a"
T="--tokens work/eval6.tokens.bin --ref work/eval6.ref.bin"
O=~/bcq/eval6
step() { echo "=== $(date +%T) $*"; }
report() { python3 $O/report.py $O/eval6.meta.json work/eval6.ref.bin $O/$1.kl work/eval6.tokens.bin > $O/$1.report.md; }
akl() { grep '^| All assistant tokens' $O/$1.report.md | cut -d'|' -f6 | tr -d ' '; }

until grep -q POOLED_DONE logs/queue_pooled.log; do
  pgrep -f queue_pooled.sh >/dev/null || { echo "queue_pooled.sh stopped without POOLED_DONE"; exit 1; }
  sleep 30
done
report v4b_cal4a; report v4b_cal4a_pooled
a=$(akl v4b_cal4a); b=$(akl v4b_cal4a_pooled)
if python3 -c "import sys; sys.exit(0 if $a <= $b else 1)"; then
  base=alloc_v4b_cal4a-v4; dm="--lam 0.60 --alpha 0.70"
else
  base=alloc_v4b_cal4a_pooled-v4; dm=""
fi
step "assistant KL cal4a $a, pooled $b -> base $base"

step cal4c flip; $PY code/bcq_quant.py $W flip --qdir $base --tag flip > logs/cal4c_flip.log 2>&1; grep -c KEEP logs/cal4c_flip.log; tail -1 logs/cal4c_flip.log
step cal4c eval6; [ -s $O/v4b_cal4c.kl ] || $PY code/bcq_eval6.py $T --out $O/v4b_cal4c.kl --qdir ~/bcq/work-cal4a/q_${base}_flip 2>&1 | tail -1
report v4b_cal4c; step "cal4c assistant KL $(akl v4b_cal4c)"

step v4a_cal4a alloc; $PY code/bcq_quant.py $W alloc --bpw 2.67 --ladder pv2,pv25,pv3,nf4b --name alloc_v4a_cal4a $dm 2>&1 | tail -1
step v4a_cal4a gptq;  $PY code/bcq_quant.py $W gptq --alloc alloc_v4a_cal4a --tag v4 --bs 2 > logs/alloc_v4a_cal4a_gptq.log 2>&1; tail -1 logs/alloc_v4a_cal4a_gptq.log
step v4a_cal4a eval6; [ -s $O/v4a_cal4a.kl ] || $PY code/bcq_eval6.py $T --out $O/v4a_cal4a.kl --qdir ~/bcq/work-cal4a/q_alloc_v4a_cal4a-v4 2>&1 | tail -1
report v4a_cal4a; step "v4a_cal4a assistant KL $(akl v4a_cal4a)"
step QUEUE4C_DONE
