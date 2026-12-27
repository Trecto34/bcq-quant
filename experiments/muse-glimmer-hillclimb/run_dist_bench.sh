#!/usr/bin/env bash
set -euo pipefail

CUT="${1:?cut}"
BACKEND="${2:?cuda|vulkan}"   # cuda or vulkan
RUNS="${3:-3}"

EXTRA=""
if [ "$BACKEND" = "cuda" ]; then EXTRA="--cuda"; fi

PROMPT_512="$(cat /home/trecto/bcq-quant/experiments/muse-glimmer-hillclimb/prompt_512.txt)"
PROMPT_3584="$(cat /home/trecto/bcq-quant/experiments/muse-glimmer-hillclimb/prompt_3950.txt)"

echo "=== Distributed bench: backend=$BACKEND cut=$CUT runs=$RUNS ==="
echo -n "BC-250 temp before: "; ssh server@192.168.3.50 'cat /sys/class/drm/card0/device/hwmon/hwmon1/temp1_input'
echo -n "RTX 3080 before: "; nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader

ssh server@192.168.3.50 "pkill -x p36-stage || true"
sleep 0.5
ssh server@192.168.3.50 "nohup /home/server/p36/.worktrees/muse-glimmer/p36-stage --muse-glimmer --role worker --listen 0.0.0.0 19060 -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq --range $CUT 52 --ctx 4096 >/tmp/p36_worker.log 2>&1 < /dev/null &"
for i in $(seq 1 60); do
  if ssh server@192.168.3.50 'grep -q "ready on" /tmp/p36_worker.log 2>/dev/null'; then break; fi
  sleep 0.5
done
ssh server@192.168.3.50 'tail -n 3 /tmp/p36_worker.log'

cd /home/trecto/p36-muse-glimmer

# 1. Exact 17-tok golden parity check
./p36-stage --muse-glimmer $EXTRA --role coordinator --connect 192.168.3.50 19060 \
  -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut "$CUT" --ctx 4096 --f16-wire \
  --token-ids 200000,200022,1556,200023,3668,373,290,7963,323,11698,43,200008,200022,140680,328,76976,200023 \
  --dump-logits "/tmp/logits_${BACKEND}_${CUT}.f32" -n 1 >/tmp/p36_parity_run.log 2>&1
echo -n "Golden parity ($BACKEND cut=$CUT): "
python3 /home/trecto/bcq-quant/experiments/muse-glimmer-hillclimb/check_parity.py \
  /home/trecto/bcq/work-muse-glimmer/golden_ref.json "/tmp/logits_${BACKEND}_${CUT}.f32" | tr '\n' ' '
echo ""

# 2. Benchmark 481 tok and 3584 tok, capturing peak RTX 3080 VRAM + BC-250 resident VRAM
for TAG in 481 3584; do
  if [ "$TAG" = "481" ]; then P="$PROMPT_512"; else P="$PROMPT_3584"; fi
  for r in $(seq 1 "$RUNS"); do
    # Sample peak nvidia-smi memory in background during run 1
    PEAK_FILE="/tmp/vram_peak_${BACKEND}_${CUT}_${TAG}.txt"
    if [ "$r" = "1" ]; then
      ( max=0; while kill -0 $$ 2>/dev/null; do
          u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo 0)
          if [ "${u:-0}" -gt "$max" ]; then max="$u"; echo "$max" > "$PEAK_FILE"; fi
          sleep 0.2
        done ) &
      MON_PID=$!
    fi
    OUT=$(./p36-stage --muse-glimmer $EXTRA --role coordinator --connect 192.168.3.50 19060 \
      -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut "$CUT" --ctx 4096 --f16-wire \
      -n 64 -p "$P" 2>&1)
    if [ "$r" = "1" ]; then
      kill "$MON_PID" 2>/dev/null || true
      wait "$MON_PID" 2>/dev/null || true
    fi
    PF=$(echo "$OUT" | grep "mg-coord: prefill" || true)
    DC=$(echo "$OUT" | grep "mg-coord: decode" || true)
    LD=$(echo "$OUT" | grep "loaded:" || true)
    echo "[$BACKEND cut=$CUT tok=$TAG run=$r] $PF | $DC"
    if [ "$r" = "1" ]; then
      echo "  load: $LD | peak_rtx_vram=$(cat "$PEAK_FILE" 2>/dev/null || echo ?) MiB"
    fi
  done
done

echo -n "BC-250 temp after: "; ssh server@192.168.3.50 'cat /sys/class/drm/card0/device/hwmon/hwmon1/temp1_input'
ssh server@192.168.3.50 "pkill -x p36-stage || true"
