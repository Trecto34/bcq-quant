#!/bin/bash
# BCQ-S vs BCQ-M gate on BC-250: one p36 process at a time.
set -u
OUT=~/bcq-runs/bcqm; cd ~/q36-port || exit 1
P=tests/long_context_security_prompt.txt
S=~/bcq-models/qwen4-35b-bcq-s; M=~/bcq-models/qwen4-35b-bcq-m
if pgrep -x p36-bench >/dev/null || pgrep -x p36-server >/dev/null; then echo BUSY; exit 2; fi
memsamp(){ while :; do awk '/MemAvailable/{print $2}' /proc/meminfo; sleep 0.5; done; }
bench(){ # name dir mode rep ctx alloc gen
  local tag=$1_$3_r$4_c$5 extra=""; [ "$3" = mtp ] && extra="--mtp-draft 5 --mtp-margin 1.0"
  memsamp > $OUT/mem_$tag.txt & local ms=$!
  ./p36-bench -m "$2" --vulkan --prompt-file $P --ctx-start $5 --ctx-max $5 --step-incr 2048 --ctx-alloc $6 \
      --gen-tokens $7 $extra --csv $OUT/bench_$tag.csv > $OUT/bench_$tag.out 2> $OUT/bench_$tag.err
  local rc=$?; kill $ms; wait $ms 2>/dev/null
  echo "$tag rc=$rc $(tail -1 $OUT/bench_$tag.csv 2>/dev/null) minavail_kb=$(sort -n $OUT/mem_$tag.txt | head -1)"
  sleep 3
}
for mode in m1 mtp; do for r in 1 2 3; do bench S $S $mode $r 2048 4096 128; bench M $M $mode $r 2048 4096 128; done; done
bench S $S m1 1 32768 65536 16; bench M $M m1 1 32768 65536 16
for n in S M; do
  d=$S; [ $n = M ] && d=$M
  ./p36-server --vulkan -m $d --ctx 4096 --port 18081 > $OUT/server_$n.log 2>&1 & sp=$!
  for i in $(seq 180); do c=$(curl -s -o /dev/null -w '%{http_code}' localhost:18081/v1/models); [ "$c" != 000 ] && break; sleep 1; done
  python3 $OUT/run.py --endpoint http://127.0.0.1:18081 --manifest $OUT/manifest.json --out $OUT/pass1_$n.json --raw-out $OUT/pass1_raw_$n.json > $OUT/pass1_$n.log 2>&1
  echo "pass1 $n rc=$? $(tail -3 $OUT/pass1_$n.log | tr '\n' ' ')"
  kill $sp; wait $sp 2>/dev/null; sleep 3
done
echo GATE_DONE
