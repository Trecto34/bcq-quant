#!/bin/bash
# Lever 1: P1 stats + P3 alloc + P4 GPTQ on cal4a + 36 cal21 rows, same BCQ-M byte limit, then eval6 + CI. Sequential.
set -u
cd /home/trecto/bcq-quant/.worktrees/bcq-research
PY=~/bcq/.venv/bin/python; W=~/bcq/work-cal4a21; A=artifacts/bcq-roadmap/2026-12-16-r1/step-2.4-lever1-cal21mix
LIMIT=13351920920   # BCQ-M step23r exact resident bytes (12.434945 GiB)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 BCQ_VRAM_MARGIN_GIB=2.0
watch_ram(){ # kill the job if MemAvailable < 2 GiB (the 22:04 freeze must not happen again)
  while kill -0 $1 2>/dev/null; do m=$(awk '/MemAvailable/{print $2}' /proc/meminfo); echo "$(date +%T),$m,$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $A/ram_vram.csv
    [ "$m" -lt 2097152 ] && { echo "RAM WATCHDOG: MemAvailable ${m} kB, killing $1" | tee -a $A/run.log; kill $1; }; sleep 2; done; }
step(){ local name=$1; shift; echo "$(date +%T) START $name" | tee -a $A/run.log
  "$@" > $A/$name.log 2>&1 & local p=$!; watch_ram $p; wait $p; local rc=$?
  echo "$(date +%T) END $name rc=$rc" | tee -a $A/run.log; [ $rc = 0 ] || exit $rc; }
step stats $PY -u code/bcq_quant.py --src ~/bcq/src --work $W stats --bs 4
step alloc $PY -u code/bcq_quant.py --src ~/bcq/src --work $W alloc --bpw 2.836164 --name alloc_v4b_l1_12p43g --ladder pv2,pv25,pv3,nf4b --scales u8 --lam 0.60 --alpha 0.70
$PY tests/step23/exact_resident.py $W/alloc_v4b_l1_12p43g.json > $A/resident_alloc.json
T=$($PY -c "import json;print(json.load(open('$A/resident_alloc.json'))['total'])"); echo "exact total $T limit $LIMIT" | tee -a $A/run.log
[ "$T" -le "$LIMIT" ] || { echo "OVER LIMIT, stop" | tee -a $A/run.log; exit 3; }
step gptq $PY -u code/bcq_quant.py --src ~/bcq/src --work $W gptq --alloc alloc_v4b_l1_12p43g --tag l1 --bs 2 --scales u8 --cb gauss
grep -qE "escalated|OutOfMemory|resume from" $A/gptq.log && echo "WARN: escalation/OOM/resume in gptq.log" | tee -a $A/run.log
[ "$(ls $W/q_alloc_v4b_l1_12p43g-l1 | grep -c '^layer')" = 40 ] || { echo "MISSING LAYERS" | tee -a $A/run.log; exit 4; }
step eval6 $PY -u code/bcq_eval6.py --tokens ~/bcq/eval6/eval6.tokens.bin --ref ~/bcq/eval6/eval6.ref.bin --out $A/candidate_eval6.kl --qdir $W/q_alloc_v4b_l1_12p43g-l1 --ck ~/bcq/eval6/l1.kl.ck
S23=artifacts/bcq-roadmap/2026-12-16-r1/step-2.3-budget-12.5g/candidate_eval6.kl
$PY tests/eval6/ci.py ~/bcq/eval6/eval6.meta.pc.json ~/bcq/eval6/eval6.tokens.bin $S23 $A/candidate_eval6.kl --min-delta 0.0 > $A/ci_vs_step23r.txt 2>&1
$PY tests/eval6/ci.py ~/bcq/eval6/eval6.meta.pc.json ~/bcq/eval6/eval6.tokens.bin ~/bcq/eval6/v4a_cal4a_u8alloc.kl $A/candidate_eval6.kl --min-delta 0.005 > $A/ci_vs_baseline.txt 2>&1
$PY ~/bcq/eval6/report.py ~/bcq/eval6/eval6.meta.pc.json ~/bcq/eval6/eval6.ref.bin $A/candidate_eval6.kl ~/bcq/eval6/eval6.tokens.bin > $A/candidate_eval6.report.md 2>&1
echo "$(date +%T) LEVER1_DONE" | tee -a $A/run.log; cat $A/ci_vs_step23r.txt $A/ci_vs_baseline.txt
