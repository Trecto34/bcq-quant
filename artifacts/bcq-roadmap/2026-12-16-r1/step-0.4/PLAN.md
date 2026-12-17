# Step 0.4 — End-to-End 40-Layer Validation (`vram_ok` + Async `Streams.save`)

## PLAN
- Baseline Commit / Artifact: repo commit `9ee6e3cc61b247b4347acfa015a61425ff71aa76`; baseline pack `v4a-cal4a-u8` on BC-250 at `/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8` (11.97 GiB GPU weights, q8 PLE 20.27 GiB CPU mmap; Step 0.2/0.3 pack). Runtime `/home/server/q36-port/p36-bench` and `p36-eval` / `p36-server` (`--vulkan`).
- Target Footprint & Hardware Constraints: inference only on BC-250 (`ssh server@192.168.3.50`, 15.34 GiB UMA). Approved resident budget `< 12.0 GiB` GPU weights; UMA headroom checked during bench; remote `/dev/nvme0n1p2` free ~32 GiB (86% used) before/after; local artifact writes < 1 MiB. PC RTX 3080 CUDA/torch cannot execute the 40-layer forward (`torch.cuda.is_available()=False` in this worktree as in Step 0.1), so the e2e validation is performed by the PreonStar BCQ runtime on the BC-250.
- Exact Commands (remote, via SSH):
  - `cd /home/server/q36-port`
  - `/home/server/q36-port/p36-bench --vulkan -m /home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8 --prompt-file /tmp/bench_prompt.txt --ctx-start 2048 --ctx-max 4096 --ctx-alloc 8192 --gen-tokens 64 --csv /tmp/p36-bench-e2e.csv` (all 40 BCQ layers; with memory sampler)
  - `/home/server/q36-port/p36-bench --vulkan -m ... --prompt-file /tmp/bench_prompt_32k.txt --ctx-start 32768 --ctx-max 32768 --ctx-alloc 65536 --gen-tokens 16 --csv /tmp/p36-bench-e2e-32k-dec.csv`
  - `/home/server/q36-port/p36-eval --vulkan -m ... --suite hard-smoke --ctx 2048 --plain --nothink --tokens 1024 --trace /tmp/p36-eval-hard-smoke-1024.json`
  - Pass@1 regression gate re-run on the same pack: `python3 tests/eval_pass1/run.py --endpoint http://127.0.0.1:18081 ...` with `p36-server --vulkan -m ... --ctx 4096 --port 18081` (SSH tunnel).
- APPROVE Gate:
  - All 40 layers execute without OOM, Vulkan/stream corruption, or NaN/Inf; bench and eval exit cleanly with complete CSV/trace outputs.
  - Resident GPU footprint stays `< 12.0 GiB` and 40-layer UMA available stays positive (no OOM); record model load time, prefill/decode `t/s`, ctx buffer sizes.
  - `p36-eval hard-smoke` (full-budget 1024 tokens) and `pass@1` suite match expected baseline behavior without unexplained quality/speed regression: pass@1 suite has zero harness errors and QA/generation scores equal Step 0.2 baseline (`1.0`/`1.0`); hard-smoke report parsed with per-case states; throughput in baseline family (decode ~66–97 t/s, prefill >1,000 t/s, model load ~19 s).
  - Telemetry + eval JSON artifacts and `PLAN.md`/`OUTPUT.md`/`DECISION.md` + ledger record written.
- REJECT Gate:
  - OOM / Vulkan allocation failure, NaN/Inf or corrupted saved weights, missing 40-layer completion, resident footprint >= 12.0 GiB, unexplained quality/speed regression vs Step 0.2/0.3, or missing artifacts/ledger.
