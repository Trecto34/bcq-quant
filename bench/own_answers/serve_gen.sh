#!/bin/bash
# On the BC-250: serve_gen.sh MODEL_DIR (default BCQ-M). Needs prompts.jsonl and gen.py beside it; writes out.jsonl; resumes.
M=${1:-$HOME/bcq-models/qwen4-35b-bcq-m}
pgrep -x 'p36-bench|p36-server|p36|p36-perplexity' && { echo BUSY; exit 2; }
cd ~/p36; ./p36-server --vulkan -m "$M" --ctx 8192 --port 18081 --mtp-draft 5 --mtp-margin 1.0 > ~/bcq-runs/think/server.log 2>&1 & s=$!
for i in $(seq 120); do curl -sf localhost:18081/v1/models >/dev/null && break; sleep 1; done
python3 ~/bcq-runs/think/gen.py ~/bcq-runs/think/prompts.jsonl ~/bcq-runs/think/out.jsonl http://127.0.0.1:18081; kill $s; wait $s
