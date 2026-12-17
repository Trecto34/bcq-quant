#!/bin/bash
# p36 eval6 (decode M=1, default KV q8/q4), BCQ-S then BCQ-M; one process at a time.
O=~/bcq-runs/bcqm/eval6; R=~/scratch/eval6q4
pgrep -x p36-bench >/dev/null || pgrep -x p36-server >/dev/null && { echo BUSY; exit 2; }
for n in s m; do
  ~/q36/p36-perplexity -m ~/bcq-models/qwen4-35b-bcq-$n --tokens $R/eval6.tokens.bin --kl-ref $R/eval6.ref.bin --kl-out $O/$n.kl > $O/$n.log 2>&1
  echo "$n rc=$? $(tail -1 $O/$n.log)"; sleep 5
done; echo EVAL6_DONE
