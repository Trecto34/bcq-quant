# Step 0.3 — Test Inference-Time Repetition Penalty (~1.3) on Low-Bit Reasoning/Coding

## PLAN
- Baseline Commit / Artifact: repo commit `9ee6e3cc61b247b4347acfa015a61425ff71aa76`; baseline pack `v4a-cal4a-u8` on BC-250 at `/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8` (Step 0.2 baseline; assistant KL 0.061921). Runtime `/home/server/q36-port/p36-server --vulkan`, ctx 8192, model loaded 11.97 GiB GPU + shared q8 PLE CPU mmap.
- Target Footprint & Hardware Constraints: inference only on BC-250 via SSH tunnel; no weights/VRAM change (request-only `repeat_penalty`). Remote `/dev/nvme0n1p2` free ~32 GiB at plan time (86% used); this step writes < 1 MiB artifacts, floor >= 20 GiB free; abort if below. Local artifacts < 1 MiB.
- Sweep Config:
  - New deterministic suite `tests/rep_penalty/manifest.json`: 16 tasks — 8 reasoning multiple-choice QA (`reason_01..08`) + 8 hidden-test coding tasks (`code_01..08`: LIS, RPN, LRU, merge intervals, top-k frequent, min-window substring, coin change, num islands). `tests/rep_penalty/sweep.py`: stdlib-only, reuse grading conventions from Step 0.2; coding tests run in isolated subprocess (5 s timeout; only safe stdlib imports allowed: collections/heapq/bisect/math/functools/itertools/typing/operator/re/string/array; no dunder attributes).
  - Settings: `repeat_penalty ∈ {1.0 (baseline/off), 1.2, 1.3, 1.4}`; greedy `temperature=0`, `top_p=1`, `top_k=0`, `seed=0`, `think=true`, `max_tokens=1024`, fixed system prompt, thinking budget default (server reserves 1/3 of max_tokens for final answer).
  - Metrics per setting: separate `reasoning.score` (QA, 8 tasks) and `coding.pass@1` (8 tasks), overall `generation_pass@1` (= coding), `repetition_rate` (8-token ngram or nonempty line repeated >=2 in reasoning+content), `loop_rate` (same repeated >=3), `truncation_rate`, `mean_output_tokens` (completion tokens incl. thinking), `mean_latency_s` / `total_latency_s`, `mean_decode_tps`, `harness_errors`. Per-task raw reasoning+content saved in `raw_rep_penalty.json`.
  - Exact Commands:
    - Remote server already started: `/home/server/q36-port/p36-server --vulkan -m /home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8 --ctx 8192 --host 127.0.0.1 --port 18081`
    - Tunnel: `ssh -N -L 18081:127.0.0.1:18081 server@192.168.3.50`
    - Sweep: `python3 tests/rep_penalty/sweep.py --endpoint http://127.0.0.1:18081 --manifest tests/rep_penalty/manifest.json --baseline v4a-cal4a-u8 --out artifacts/bcq-roadmap/2026-12-16-r1/step-0.3/rep_penalty_sweep.json --raw-out artifacts/bcq-roadmap/2026-12-16-r1/step-0.3/raw_rep_penalty.json`
- APPROVE Gate:
  - Zero harness/transport errors in every setting; manifest validation passes (no hidden test lines in prompts).
  - At least one penalty in `{1.2,1.3,1.4}` gives a measurable loop/repetition reduction vs `1.0`: `loop_rate` reduction >= 0.10 absolute (at least 2 of 16 tasks) AND paired 95% bootstrap CI for loop reduction excludes 0 (4000 task resamples, seed 0).
  - No pass@1 regression outside paired 95% bootstrap CI: neither overall/coding pass@1 has CI upper < 0 vs baseline, and coding pass@1 drop <= 0.05 absolute.
  - Throughput tolerance: mean decode t/s >= 0.90x baseline `1.0` setting.
- REJECT Gate:
  - Loop rate unchanged/worse for all candidate penalties (no significant reduction), or pass@1 regresses outside bootstrap CI, or throughput drops > 10%, or harness errors / missing artifacts. On REJECT, keep `repeat_penalty=1.0` (server default) and record rollback state.
