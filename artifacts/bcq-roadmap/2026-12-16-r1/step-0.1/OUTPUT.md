# Step 0.1 — Output

- Observed Metrics:
  - Baseline `v4a-cal4a-u8` assistant-turn KL: **0.061921** (matches documented `0.0619`), 95% bootstrap CI **[0.057055, 0.067049]**, width **0.009994** (seed 0, 4,000 resamples, 79 assistant chunks, 47,398 tokens, stratified by domain).
  - Non-chat KLD (24 non-chat P4 GPTQ rows from `q_alloc_v4a_cal4a_u8-v4u8/kld.json`): **0.116116**, 95% CI **[0.091319, 0.140808]**, width **0.049488**.
  - WikiText-2 PPL (eval6 `prose`, 20 chunks / 20,480 tokens): BCQ **6.761856**, 95% CI **[5.729035, 7.822616]**, width **2.093581**; BF16 teacher **6.543382**, 95% CI **[5.546673, 7.559111]** (width 2.012438).
  - Paired-diff smoke check (`v4a-cal4a-u8alloc` vs previous `v4a-cal4a_u8` backing, 79 paired chunks): A 0.0619, B 0.0671, Δ **-0.0052**, 95% CI **[-0.0070, -0.0034]**, gate `|Δ|>=0.005` → `significant`; paired CI width **0.0036** (half-width 0.0018), so the `0.005` KL gate is resolvable with current 79 assistant chunks.
  - Determinism: second summary run with same seed produced byte-identical JSON (`cmp` PASS).
- Generated Artifacts:
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.1/baseline_v4a_cal4a_u8_eval6.json` (sha256 `9ac9d64e…`)
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.1/baseline_v4a_cal4a_u8_eval6.report.md` (independent `report.py` rerun, sha256 `bb51a04b…`)
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.1/ci_smoke_baseline_vs_preu8.txt` (sha256 `170790a0…`)
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.1/tests_eval6_ci.patch` (new `tests/eval6/ci.py`, sha256 `fabdfe90…`)
  - `tests/eval6/ci.py` (new harness script: paired deterministic chunk bootstrap with 0.005 gate + single-model summary JSON)
- Disk / Runtime:
  - `/dev/nvme0n1p2` free before: 75,201,540,096 B (70.04 GiB); after: 75,202,342,912 B (70.04 GiB); no large cache/checkpoint writes (step artifacts 32 KiB). Pre-flight floor 5 GiB passed; partition remains 97% used — full cleanup guardrail is Step 0.5.
- Anomalies / Notes:
  - No GPU in worktree (`torch.cuda.is_available()=False`, `nvidia-smi` unavailable), so the 40-layer forward was not re-executed; the frozen baseline raw dump `~/bcq/eval6/v4a_cal4a_u8alloc.kl` (sha256 `e80bd4f2…`, produced from `q_alloc_v4a_cal4a_u8-v4u8` on 2026-12-10) was verified by hash and re-scored by the new CI script + `report.py`.
  - Non-chat KLD bootstrap resamples the 24 per-row KLD values in `kld.json`; token-level rows for non-chat P4 eval were not retained, so its CI is row-level.
  - Token volume: existing eval6 dump is already full 120 chunks / 122,880 tokens (47,398 assistant tokens); no new teacher ref was generated (requires GPU). Decision gates now require `|Δ assistant KL| >= 0.005` plus paired 95% CI excluding 0 in `tests/eval6/ci.py`; no 0.001 jitter threshold remains.
