# Step 0.2 — Add `pass@1` Coding/Tool Gate & Separate QA from Generation

## PLAN
- Baseline Commit / Artifact: repo commit `9ee6e3cc61b247b4347acfa015a61425ff71aa76`; baseline quantized checkpoint `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-v4u8` (assistant KL 0.061921, Step 0.1 baseline). Packed for runtime as `qwen4-35b-bcq-v4a-cal4a-u8` from the same qdir with expert u8 scales, `bcq_pack.py --ple-manifest v4a_cal4a_bcq.json`; runtime PLE is the shared `bcq-models/ple/ple_q8_0.gguf` Q8 PLE (same base Qwen4 PLE table; manifest entry patched to the Q8 layout used by the other BCQ packs).
- Target Footprint & Hardware Constraints: inference runs **only on the BC-250** (`ssh server@192.168.3.50`, `/home/server/q36-port/p36-server`, 16 GB UMA), not on the PC RTX 3080. Remote partition `/dev/nvme0n1p2` free at plan time ~45 GiB; baseline pack is ~12 GiB, require >= 15 GiB free after copy; abort if below. Local artifact writes < 1 MiB.
- Suite & Eval Config:
  - `tests/eval_pass1/manifest.json`: 16 deterministic tasks — 6 static QA multiple-choice (`ANSWER: <letter>`), 5 hidden-test Python coding tasks, 5 structured tool-call / no-tool decision tasks. `tests/eval_pass1/run.py`: stdlib-only runner/grader; code tests run in isolated subprocess (5 s timeout, imports/dunders/banned calls rejected); tool outputs parsed as strict JSON objects and checked against manifest schema/value rules; loop metric = repeated 8-token ngram >=3 or nonempty line >=3; truncation = `finish_reason == length` OR `completion_tokens >= max_tokens`.
  - Decoding: greedy `temperature=0`, `top_p=1`, `top_k=0`, `seed=0`, `think=false`; per-task max tokens in manifest (QA 16, code 80–128, tool 48–64); system prompt fixed; `p36-server` context 4096, no MTP.
  - Exact Commands:
    - Remote server (via SSH): `/home/server/q36-port/p36-server --vulkan -m /home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8 --ctx 4096 --host 127.0.0.1 --port 18081`
    - SSH tunnel: `ssh -N -L 18081:127.0.0.1:18081 server@192.168.3.50`
    - Eval: `python3 tests/eval_pass1/run.py --endpoint http://127.0.0.1:18081 --manifest tests/eval_pass1/manifest.json --baseline v4a-cal4a-u8 --out artifacts/bcq-roadmap/2026-12-16-r1/step-0.2/baseline_pass1_report.json --raw-out artifacts/bcq-roadmap/2026-12-16-r1/step-0.2/raw_generations.json`
    - Determinism check: re-grade `raw_generations.json` with `--responses` and compare JSON byte-for-byte with the report.
- APPROVE Gate:
  - Manifest validation passes (16 tasks, unique IDs, hidden `test_code` not present in prompts, QA prompts only ask for `ANSWER:`).
  - All 16 tasks execute end-to-end with zero harness/transport errors and raw generations saved.
  - Report emits separate QA score (`qa.score`) and generation metrics (`generation.pass@1`, with `code` and `tool` breakdowns), plus `loops.loop_rate` and `loops.truncation_rate`; QA and generation are not merged into one score.
  - Re-grading saved raw responses is byte-identical.
- REJECT Gate:
  - Harness crash, missing task response, transport/harness error, leaked grading answer/test in prompt, missing separate QA/generation breakdown, or grading non-deterministic.
