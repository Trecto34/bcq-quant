# BCQ Quant Roadmap — Consolidated Learnings (2026-12-16, run `2026-12-16-r1`)

Baseline throughout: **`v4a-cal4a-u8`** (pack also referenced as `qwen4-35b-bcq-v4a-cal4a-u8` on BC-250). Baseline documented metrics: eval6 assistant KL **0.061921**, 95% CI [0.057055, 0.067049], width 0.009994; non-chat KLD 0.116116; WikiText-2 PPL 6.761856; Step 0.2 pass@1 QA **1.0** / generation **1.0**.

All steps recorded in `ledger.jsonl`. Nothing committed or pushed.

## Decision table

| Step | Attempt | Result | Status |
|---|---|---|---|
| 0.1 | Bootstrap CIs + 0.005 KL gate in `tests/eval6/ci.py` | Deterministic seed 0, 4000-resample paired/chunk bootstrap; baseline reproduced 0.061921; CI width 0.009994; smoke Δ -0.0052 CI [-0.0070,-0.0034] | APPROVED |
| 0.2 | Deterministic pass@1 coding/tool + separate static QA suite | QA 6/6 = 1.0; generation pass@1 10/10 = 1.0 (code 5/5, tool 5/5); loops 0/16; trunc 0/16; mean 21.438 tokens; 0 harness errors; deterministic regrade | APPROVED |
| 0.3 | Inference repetition penalty sweep {1.0,1.2,1.3,1.4} on 16 reasoning/coding tasks | No penalty reduced loops without quality loss; 1.2/1.3 coding 8/8→7/8; 1.3 reasoning 6/8 (degenerate thinking); 1.4 coding 2/8 + 25% truncations | REJECTED (rollback 1.0) |
| 0.4 | Full 40-layer BC-250 Vulkan validation | 11.97 GiB resident; prefill 1269/1228/1122 t/s @2k/4k/32k; decode 96.5/97.0/66.7 t/s; model load ~19.3 s; hard-smoke 7/12 @1024 tokens | APPROVED |
| 0.5 | Disk hygiene guardrail | `tests/disk_hygiene/guard.py` fail-closed 15 GiB/10%; PC ~50% free; BC-250 ~34 GiB free (86% used); stale refs quarantined; active packs verified | APPROVED |
| 1.1 | Qronos + spherical GPTQ norm retraction | VRAM pass (6.871 GiB peak alloc probe; 9,326 MiB nvidia-smi full run); corpus proxy 0.1545→0.1523 but full eval6 assistant KL 0.061921→0.062654 (Δ -0.000733, CI [-0.0025,+0.0011]) noise | REJECTED (rollback off) |
| 1.2 | ThinQuant thin subspace rotation vs WHT-32 | gate_up: outlier ℓ4 -28.1% but weighted quant error -1.79% (<5% gate); down: ADMM diverged, quant error -0.66%; within time/VRAM/state budget but no clean gain | REJECTED (early disqualify) |
| 1.3 | CASA sensitivity + MIXQUANT tail regularization in P3 allocator | Resident 11.978 GiB <12; safeguards feasible (min layer bpw 2.417→2.501, max low frac 0.682→0.600, min high/layer 4→12); predicted obj 0.19469→0.18206, but full eval6 assistant KL 0.061921→0.066794 (Δ -0.0049, CI [-0.0065,-0.0032]) degraded | REJECTED (rollback scalar alloc) |

Stage 0 is complete (with 0.3 rejected/rolled back). Stage 1.1–1.3 are rejected; Step 1.4 (GEMQ vs RoCo RMSNorm-only) is next.

## What we learned

### Measurement and gating
- The eval6 assistant KL baseline is noisy at fine scales: 95% CI width 0.009994 on 79 assistant chunks/47,398 tokens. A **0.001** jitter is meaningless; the 0.005 gate + paired CI excluding 0 (Step 0.1) is the right decision rule.
- **Small local corpus/KL proxies lie**: Step 1.1 improved the 32-row local corpus kld_mean (0.1545→0.1523) and WikiText-2 PPL (6.7619→6.7374) while full eval6 assistant KL moved worse/noise (0.0619→0.0627). Step 1.3 also improved the allocator's predicted objective (0.1947→0.1821) but degraded full eval6 (0.0619→0.0668). Full eval6 + CI must remain the gate before BC-250 packing/pass@1.
- **Early disqualification works**: eliminate candidates at layer/proxy pre-screen (or corpus proxy) when the signal is far below gate; only promote eval6 winners to pack/BC-250/pass@1. This saved a full BC-250 pack + pass@1 cycle on 1.1/1.2/1.3.
- Separate **static QA** from **generative pass@1**; the v1 suite hit a ceiling (16/16 baseline), so it is a regression gate, not a hard discrimination benchmark. Step 0.3 should use harder/longer tasks if repeated.
- Keep raw outputs + deterministic regrade; all Step 0.2/0.3/0.4 artifacts were reproducible.

### Step 0.3 repetition penalty / loop metric
- Corrected loop metric: measure repetition **within reasoning and within content separately** (12-token ngram or long line); the naive combined `reasoning + content` metric false-positived normal reasoning-draft/final-code duplication (e.g. `else:`, `self._data.move_to_end(key)`, code fences).
- Baseline produced no strict loop-rate failures under the corrected metric, but raw reasoning showed degenerate overthinking: at 1.3, `reason_01` produced 2,788 chars of run-on reasoning with no `ANSWER:` line and `reason_03` a 3,697-char synonym-soup wrong answer; at 1.4 some tasks hit 684 reasoning tokens/688 total and emitted only 4 content tokens.
- Repetition penalty is not free: 1.2/1.3 cost coding pass@1 (8/8→7/8) and 1.4 severely regressed pass@1 (2/8) with truncations. Keep `repeat_penalty=1.0`; server's built-in thinking-loop guard stays default.

### Step 0.4 BC-250 runtime lessons
- Baseline `v4a-cal4a-u8` BCQ runs all 40 layers at 11.97 GiB GPU weights + 20.27 GiB CPU-mmap q8 PLE, 15.34 GiB UMA. Measured throughput: prefill **1269/1228/1122 t/s** and decode **96.5/97.0/66.7 t/s** at ctx 2048/4096/32768; load ~19.2–19.4 s.
- `p36-eval hard-smoke` is budget-sensitive: 256-token run was 3/12 passed, 8 incomplete (budget-limited); 1024-token full-budget run was **7/12 passed, 3 failed, 2 incomplete**.
- **Only one resident model process at a time**: a leftover `p36-bench` plus a second memory sampler caused RADV allocation failure (`273,678,336 bytes`); after cleanup/rerun all passed. Always verify process liveness before launching another model load.
- `p36-bench` requires `--ctx-max` prompt tokens; short prompt failed with "need at least --ctx-max=4096" until regenerated.
- `Streams.save` async path in `bcq_eval6.py` was exercised on the PC torch path in prior work; this worktree has no GPU-visible torch in step 0.1, so 0.4's e2e validation used PreonStar full-model Vulkan runs.

### Step 0.5 disk hygiene / operational hygiene
- Enforced fail-closed floor `tests/disk_hygiene/guard.py` (`>=15 GiB` and `>=10%` free; negative test exit 1).
- PC `/dev/nvme0n1p2` ~937 GiB free (50%); BC-250 `/dev/nvme0n1p2` ~34 GiB free (86% used; active BCQ packs ~86 GiB + models ~30 GiB). Largest single active pack ~14 GiB; remote headroom is tight.
- Pruned/quarantined: stale generated refs (`fable.ref.bin` 4 GiB, `mini12.ref.bin` 403 MiB) to `/home/server/scratch/quarantine`; local `bcq-eval6/cache` 35 MiB; duplicate 19 GiB local qdir; duplicate PreonStar checkout; old backups. Rejected Step 1.1 `step11q` qdir+ck 24.5 GiB and rejected Step 1.3 candidate qdir+ck 25.5 GiB were pruned after artifacts/ledger were recorded (PC ended ~902 GiB free).
- Brido keyed note written: `step-1.1-qronos-rejected` (`chat:mcp-note-e7157d307152`) via `brido_memory(action="write", ...)`.

### Step 1.1 Qronos/spherical norm retraction
- Implemented `qronos_retract()` + `norm_stats()` and isolated CLI flags `--qronos-retract/--qronos-alpha` in `code/bcq_quant.py`; existing GPTAQ (`--gptaq-alpha`) self-test passes. Default off leaves baseline path unchanged.
- VRAM is safe on RTX 3080: layer-18 probe peak **6.871 GiB allocated / 7.635 GiB reserved**; full 40-layer run observed up to **9,326 MiB nvidia-smi used** (includes desktop/context), `<10 GiB`, no OOM/NaN/Inf.
- Full eval6: assistant KL **0.062654** vs **0.061921** (Δ -0.000733, 95% CI [-0.0025,+0.0011]) = noise/below 0.005 gate; all-6 KL 0.3010 vs 0.2996; WikiText-2 PPL 6.737364 vs 6.761856. Local corpus gain did not replicate. Rejected; candidate disqualified before BC-250 pass@1.

### Step 1.2 ThinQuant subspace rotation
- Implemented arXiv:2609.36120v1 Algorithm 1 selection + thin ADMM eqs 8/24–28 + orthogonal completion in `tests/step12/thinquant_probe.py`.
- Layer 0 `gate_up` (d=2048, pv2, 16 experts, B=512, r=512, 80 iters): **7.54 s** total, peak **4.568 GiB**, rotation state **0.03613 GiB** (`<=0.51 GiB` budget); centered activation-outlier ℓ4 objective **8,945.9 → 6,431.5 (-28.1%)**, but held-out activation-weighted quant error only **0.092273 → 0.090624 (-1.79%)**, below the 5% pre-screen gate.
- Supplementary `down_proj` (d=512): 9.14 s, peak 4.570 GiB, state 0.00684 GiB; ADMM objective **diverged from WHT init** (1.85e4 → 2.36e5); quant error only **-0.66%**.
- Lessons: smoothing activation outliers does not automatically reduce BCQ weight-quant error under WHT-32; activation objective is not a sufficient proxy; learned dense subspace rotation cannot be folded cleanly into current `bcq_pack.py`/WHT-32 shader format without Stage 3 format/shader work; per-projection (especially down) needs separate treatment. Early disqualified; no BC-250 pass@1.

### Step 1.3 CASA + MIXQUANT allocation
- Recollected P1 stats (~7.4 min; layer 1 JIT 79 s, rest ~9–10 s/layer); scalar allocator reproduced original baseline counts closely (`{6623,5411,6995,1451}` vs `{6620,5409,7001,1450}`, pred_obj 0.194690 vs 0.194798).
- Added flags to `cmd_alloc`: `--casa` (diagonal Kronecker sensitivity multiplier `clamp(sqrt(kappa_in*kappa_out),1,100)` using P1 input/output second moments), `--mixquant-tail` with `--min-layer-bpw`, `--max-low-frac`, `--min-high-frac`, and `--resident-base-json` guard.
- Candidate allocation met footprint gates: resident **11.978 GiB** (`<12.0`), min layer bpw **2.4167→2.5007**, max lowest-codec frac **0.6816→0.5996**, min high-codec experts/layer **4→12**, predicted objective **0.19469→0.18206 (-6.5%)**.
- Reality check: full 40-layer GPTQ + eval6 degraded assistant KL **0.061921→0.066794** (Δ -0.0049, CI [-0.0065,-0.0032], wrong direction/below gate); all-6 KL 0.2996→0.3049; PPL 6.7619→6.7656; corpus proxy also worse 0.1545→0.1590. Rejected; candidate disqualified before BC-250 pass@1 and pruned; rollback to `alloc_v4a_cal4a_u8` / scalar P3.
- Lesson: scalar ratio/proxy model is not reliable for CASA/tail reallocations; the candidate's higher pv2 count (7,120 vs 6,623) despite more nf4b hurt real eval6; full GPTQ + eval6 is decisive.

## Current workspace state
- Baseline remains `v4a-cal4a-u8` (`alloc_v4a_cal4a_u8`, WHT-32, u8 expert scales); no candidate has beaten it today.
- Experimental code remains uncommitted in `code/bcq_quant.py` (`qronos_retract`, `qronos` flags, CASA/MIXQUANT alloc flags), default-off except allocator flags only active when passed. Tests/scripts added under `tests/{eval6,eval_pass1,rep_penalty,disk_hygiene,step11,step12}`. `code/__pycache__` restored; `.gitignore` is environment-generated/untracked.
- Artifacts + ledger: `artifacts/bcq-roadmap/2026-12-16-r1/` (steps 0.1–0.5, 1.1–1.3, `ledger.jsonl`).
- Disk: PC `/dev/nvme0n1p2` ~902 GiB free; BC-250 ~34 GiB free (active packs retained). Baseline `step11b` qdir and `work-cal4a/stats` retained.
- Next roadmap step: **Step 1.4 — A/B GEMQ router tuning vs ProQuant RoCo (RMSNorm-only)** on top of the unchanged baseline; keep full eval6 + CI as the gate and avoid repeating proxy-only promotion.
