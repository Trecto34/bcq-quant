#!/usr/bin/env bash
set -euo pipefail

EXP="/home/trecto/bcq-quant/experiments/muse-glimmer-hillclimb"
GOLD="/home/trecto/bcq/work-muse-glimmer/golden_ref.json"
TIDS="200000,200022,1556,200023,3668,373,290,7963,323,11698,43,200008,200022,140680,328,76976,200023"
GREEDY_P="Explain in three concise sentences why memory bandwidth limits autoregressive LLM decoding."

echo "=== GATE 1: 1x BC-250 golden parity (2-stage localhost [0,26)->[26,52)) ==="
ssh server@192.168.3.50 'bash -c "
cd /home/server/p36/.worktrees/muse-glimmer
pkill -x p36-stage || true; sleep 0.3
nohup ./p36-stage --muse-glimmer --role worker --listen 127.0.0.1 19061 -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq --range 26 52 --ctx 4096 >/tmp/bc250_w.log 2>&1 < /dev/null &
for i in \$(seq 1 60); do grep -q \"ready on\" /tmp/bc250_w.log 2>/dev/null && break; sleep 0.5; done
./p36-stage --muse-glimmer --role coordinator --connect 127.0.0.1 19061 -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq --cut 26 --ctx 4096 --token-ids '"$TIDS"' --dump-logits /tmp/bc250_logits.f32 -n 1 >/tmp/bc250_p.log 2>&1
pkill -x p36-stage || true
"'
scp -q server@192.168.3.50:/tmp/bc250_logits.f32 /tmp/bc250_logits.f32
python3 "$EXP/check_parity.py" "$GOLD" /tmp/bc250_logits.f32

echo "=== GATE 2: CUDA worker-role golden parity (BC-250 [0,37) -> PC CUDA [37,52) + lm_head) ==="
PC_IP=$(ip route get 192.168.3.50 | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}')
echo "PC IP toward BC-250: $PC_IP"
cd /home/trecto/p36-muse-glimmer
pkill -x p36-stage || true; sleep 0.3
nohup ./p36-stage --muse-glimmer --cuda --role worker --listen 0.0.0.0 19062 -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --range 37 52 --ctx 4096 >/tmp/pc_cuda_w.log 2>&1 < /dev/null &
for i in $(seq 1 60); do grep -q "ready on" /tmp/pc_cuda_w.log 2>/dev/null && break; sleep 0.5; done
tail -n 3 /tmp/pc_cuda_w.log
ssh server@192.168.3.50 'bash -c "
cd /home/server/p36/.worktrees/muse-glimmer
./p36-stage --muse-glimmer --role coordinator --connect '"$PC_IP"' 19062 -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq --cut 37 --ctx 4096 --f16-wire --token-ids '"$TIDS"' --dump-logits /tmp/cuda_worker_logits.f32 -n 1 >/tmp/bc250_cw.log 2>&1
cat /tmp/bc250_cw.log | tail -n 6
"'
pkill -x p36-stage || true
scp -q server@192.168.3.50:/tmp/cuda_worker_logits.f32 /tmp/cuda_worker_logits.f32
python3 "$EXP/check_parity.py" "$GOLD" /tmp/cuda_worker_logits.f32

echo "=== GATE 3: 1x BC-250 greedy + needle 50% (~2K) + needle 100% (~3.8K) + full drm-resident ==="
ssh server@192.168.3.50 'bash -c "
cd /home/server/p36/.worktrees/muse-glimmer
./p36 --vulkan -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq -c 4096 --temp 0 --nothink -n 64 -p \"'"$GREEDY_P"'\" >/tmp/greedy_bc250.txt 2>/tmp/greedy_bc250.err
echo \"--- 1x BC-250 greedy ---\"
cat /tmp/greedy_bc250.txt
echo \"\"
./p36 --vulkan -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq -c 4096 --temp 0 --nothink -n 64 -p \"\$(cat /tmp/needle_50.txt)\" >/tmp/n50_bc250.txt 2>/tmp/n50_bc250.err
echo \"--- 1x BC-250 needle 50% ---\"
cat /tmp/n50_bc250.txt
echo \"\"
./p36 --vulkan -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq -c 4096 --temp 0 --nothink -n 64 -p \"\$(cat /tmp/needle_100.txt)\" >/tmp/n100_bc250.txt 2>/tmp/n100_bc250.err &
PID=\$!
sleep 22
echo \"--- 1x BC-250 full fdinfo memory ---\"
grep -E \"VmRSS|VmHWM\" /proc/\$PID/status 2>/dev/null || true
grep -h \"drm-resident\" /proc/\$PID/fdinfo/* 2>/dev/null | sort -u || true
wait \$PID
echo \"--- 1x BC-250 needle ~100% ---\"
cat /tmp/n100_bc250.txt
echo \"\"
"'

echo "=== GATE 4: Distributed CUDA cut=37 greedy + needle 50% + needle ~100% ==="
ssh server@192.168.3.50 "nohup /home/server/p36/.worktrees/muse-glimmer/p36-stage --muse-glimmer --role worker --listen 0.0.0.0 19060 -m /home/server/bcq-models/muse-glimmer-1.5-30b-bcq --range 37 52 --ctx 4096 >/tmp/p36_w37.log 2>&1 < /dev/null &"
for i in $(seq 1 60); do ssh server@192.168.3.50 'grep -q "ready on" /tmp/p36_w37.log 2>/dev/null' && break; sleep 0.5; done
cd /home/trecto/p36-muse-glimmer
./p36-stage --muse-glimmer --cuda --role coordinator --connect 192.168.3.50 19060 -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut 37 --ctx 4096 --f16-wire --nothink -n 64 -p "$GREEDY_P" >/tmp/greedy_cuda.txt 2>/tmp/greedy_cuda.err
echo "--- Dist CUDA cut=37 greedy ---"
cat /tmp/greedy_cuda.txt
echo ""
./p36-stage --muse-glimmer --cuda --role coordinator --connect 192.168.3.50 19060 -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut 37 --ctx 4096 --f16-wire --nothink -n 64 -p "$(cat $EXP/needle_50.txt)" >/tmp/n50_cuda.txt 2>/tmp/n50_cuda.err
echo "--- Dist CUDA cut=37 needle 50% ---"
grep "prompt=" /tmp/n50_cuda.err || true
cat /tmp/n50_cuda.txt
echo ""
./p36-stage --muse-glimmer --cuda --role coordinator --connect 192.168.3.50 19060 -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut 37 --ctx 4096 --f16-wire --nothink -n 64 -p "$(cat $EXP/needle_100.txt)" >/tmp/n100_cuda.txt 2>/tmp/n100_cuda.err
echo "--- Dist CUDA cut=37 needle ~100% ---"
grep "prompt=" /tmp/n100_cuda.err || true
cat /tmp/n100_cuda.txt
echo ""

echo "=== GATE 5: Distributed Vulkan cut=37 greedy equivalence ==="
./p36-stage --muse-glimmer --role coordinator --connect 192.168.3.50 19060 -m /home/trecto/bcq/packed_muse_glimmer_11p1g_bkt --cut 37 --ctx 4096 --f16-wire --nothink -n 64 -p "$GREEDY_P" >/tmp/greedy_vk.txt 2>/tmp/greedy_vk.err
echo "--- Dist Vulkan cut=37 greedy ---"
cat /tmp/greedy_vk.txt
echo ""

ssh server@192.168.3.50 "pkill -x p36-stage || true"
pkill -x p36-stage || true
echo "=== ALL GATES DONE ==="
