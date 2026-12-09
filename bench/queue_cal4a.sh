#!/bin/bash
# cal4a: cal2 rows + cal3 SWE rows, per-domain P1, domain-max P3 (lam 0.60, alpha 0.70) at v4b 2.83 bpw.
# Control: same corpus/stats with the pooled P3 term, to split corpus vs allocator. Log: ~/bcq/logs/queue_cal4a.log
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
PY=.venv/bin/python
W="--work $HOME/bcq/work-cal4a"
T="--tokens work/eval6.tokens.bin --ref work/eval6.ref.bin"
O=~/bcq/eval6
step() { echo "=== $(date +%T) $*"; }
cp -n work/sense.json work-cal2/ref_top64.pt work-cal4a/   # same P2 sense, same eval rows as cal2
step stats; $PY code/bcq_quant.py $W stats > logs/cal4a_stats.log 2>&1; tail -1 logs/cal4a_stats.log
for v in "alloc_v4b_cal4a --lam 0.60 --alpha 0.70" "alloc_v4b_cal4a_pooled"; do
  set -- $v; name=$1; shift
  step $name alloc; $PY code/bcq_quant.py $W alloc --bpw 2.83 --ladder pv2,pv25,pv3,nf4b --name $name "$@" 2>&1 | tail -1
  step $name gptq;  $PY code/bcq_quant.py $W gptq --alloc $name --tag v4 --bs 2 > logs/${name}_gptq.log 2>&1; tail -1 logs/${name}_gptq.log
  step $name eval6; [ -s $O/${name#alloc_}.kl ] || $PY code/bcq_eval6.py $T --out $O/${name#alloc_}.kl --qdir ~/bcq/work-cal4a/q_${name}-v4 2>&1 | tail -1
done
step QUEUE4A_DONE
