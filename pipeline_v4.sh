#!/bin/bash
# BCQ v4 default recipe for Qwen4-35B-A3B: own-answer calibration + Spinor pair-VQ (--preset bcq-v4).
#   WORK=~/bcq/work-NAME bash pipeline_v4.sh [text|quant|test ...]     default: quant test
#   text   once per base model, ~25 min: BC-250 writes answers with thinking; builds THINK test set + BF16 ref, and WORK/corpus.pt
#   quant  ~2 h on an RTX 3080: P1 stats, P3 alloc, P4 GPTQ v4 -> WORK/q_alloc_bcq_v4      test  ~17 min: eval6 + thinking test
# Fine-tune: also set SRC (its BF16 folder), PACK (its v3 pack on the BC-250, it writes the answers), THINK (a new folder), REF64 (its
#   ref_top64.pt, or none: then the stats step makes it), EVAL6_REF (its BF16 eval6 reference), BASE_EVAL6 and BASE_THINK (scores of its v3 pack; without them: no comparison).
# WORK needs corpus.pt, ref_top64.pt and sense.json (text makes them from ~/bcq/work-cal4a). A stopped run resumes at its last layer.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd); P=~/bcq/.venv/bin/python; Q="$P -u $R/code/bcq_quant.py --preset bcq-v4"
W=${WORK:?set WORK to a work directory}; T=${THINK:-$HOME/bcq/think}; E=~/bcq/eval6; SRC=${SRC:-$HOME/bcq/src}; H=${BC250:-bc250}   # ssh host of the BC-250
RD=bcq-runs/$(basename "$T"); REF64=${REF64:-$HOME/bcq/work-cal4a/ref_top64.pt}; EVAL6_REF=${EVAL6_REF:-$E/eval6.ref.bin}
BASE_EVAL6=${BASE_EVAL6:-$T/own_eval6.kl}; BASE_THINK=${BASE_THINK:-$T/own.kl}   # the scores to beat
LIMIT=13351920920; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p "$W/logs" "$T"; cd "$T"
run(){ local n=$1; shift; echo "$(date +%T) START $n"; "$@" > "$W/logs/$n.log" 2>&1 & local p=$!
  ( while kill -0 $p 2>/dev/null; do m=$(awk '/MemAvailable/{print $2}' /proc/meminfo); [ "$m" -lt 2097152 ] && { echo "RAM WATCHDOG $m kB"; kill $p; }; sleep 2; done ) &
  wait $p && echo "$(date +%T) END $n" || { echo "$(date +%T) FAIL $n"; tail -5 "$W/logs/$n.log"; exit 1; }; }
text(){ local O=$R/bench/own_answers
  [ -f prompts.jsonl ] || run prompts $P $O/make_prompts.py
  [ -f out.jsonl ] || { ssh $H mkdir -p $RD; scp -q prompts.jsonl $O/gen.py $H:$RD/; scp -q $O/serve_gen.sh $H:$RD/srv.sh
    run gen ssh $H bash $RD/srv.sh ${PACK:-}; grep -q GEN_DONE "$W/logs/gen.log"; scp -q $H:$RD/out.jsonl .; }
  [ -f think.tokens.bin ] && [ -f "$W/corpus.pt" ] || WORK=$W SRC=$SRC run build $P $O/build_think.py out.jsonl
  [ ! -f "$REF64" ] || cp -n "$REF64" "$W/ref_top64.pt"; cp -n ~/bcq/work-cal4a/sense.json "$W/"
  [ -f think.ref.bin ] || run ref $P $R/code/bcq_ref.py --src $SRC --tokens think.tokens.bin --out "$T/think.ref.bin" --ck "$W/ck_ref" --bs 1; }
quant(){ run stats $Q --src $SRC --work "$W" stats --bs 4; run alloc $Q --src $SRC --work "$W" alloc
  local s; s=$($P $R/tests/step23/exact_resident.py "$W/alloc_bcq_v4.json" | $P -c "import json,sys;print(json.load(sys.stdin)['total'])"); echo "size $s limit $LIMIT"; [ "$s" -le $LIMIT ]
  run gptq $Q --src $SRC --work "$W" gptq; }
test_(){ local q="$W/q_alloc_bcq_v4"
  run eval6 $P $R/code/bcq_eval6.py --src $SRC --tokens $E/eval6.tokens.bin --ref "$EVAL6_REF" --qdir "$q" --out "$W/eval6.kl" --bs 2
  run think $P $R/code/bcq_eval6.py --src $SRC --tokens think.tokens.bin --ref "$T/think.ref.bin" --qdir "$q" --out "$W/think.kl" --bs 1
  if [ -f "$BASE_EVAL6" ]; then echo "EVAL6 base - new"; python3 $R/tests/eval6/ci.py $E/eval6.meta.pc.json $E/eval6.tokens.bin "$BASE_EVAL6" "$W/eval6.kl"; fi
  if [ -f "$BASE_THINK" ]; then echo "THINK base - new"; $P $R/bench/own_answers/split.py "$BASE_THINK" "$W/think.kl"; fi; }
for s in ${@:-quant test}; do case $s in text) text;; quant) quant;; test) test_;; *) echo "unknown step $s"; exit 2;; esac; done
echo PIPELINE_DONE
