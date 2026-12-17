# Step 2.2 — Memory-Safe RFT + BARQ + GSQ-Style Joint Grid/Scale Recovery on `cal21.pt`

## PLAN
- Baseline / artifacts (locked):
  - Baseline model `v4a-cal4a-u8`: qdir `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b` (19G + ck 5.5G), frozen eval6 dump `~/bcq/eval6/v4a_cal4a_u8alloc.kl`, assistant KL **0.061921** (CI [0.057055, 0.067049]), all-6 0.2996, WikiText-2 PPL 6.761856, pass@1 QA/gen 1.0/1.0.
  - Calibration corpus `~/bcq/work-cal4a/cal21.pt` (Step 2.1, APPROVED): 124 rows x 2048, **108 train / 16 val**, PT 26.6%, code 25.8%, no eval6 leakage (max shared run 93 tokens).
  - Format: zero shader change, BCQ v3.0, packed BC-250 resident weight size must stay **< 12.0 GiB** (baseline 11.978 GiB).
- Hardware (strict): RTX 3080 10 GB, peak VRAM **< 9.5 GiB** (micro-batching, activation checkpointing of the expert decode already in `cmd_polish`), 32 GB RAM. All GPU jobs strictly sequential. Pre-flight: guard OK (898.44 GiB free), `uptime -s` 2026-12-17 08:10:52, RAM 19 Gi free / 27 available, GPU 461 MiB used.
- Implementation (`tests/step22/gsq_rft.py`, reusing `cmd_polish`'s per-layer machinery):
  - Per layer: BF16 teacher stream on `cal21.pt` (eval6-style via `lm.run_layer`), install P4 packed layer, freeze trunk/attention/shared-expert (q8r/q6r) exactly as `cmd_polish`.
  - Trainable: expert codebooks `cb_{proj}_{codec}` (continuous vector-quantizer entries), `u8` scales (`theta` = log-scale offsets), nf4b levels. Codes: STE nearest-entry re-assignment updated every `--reassign-every` steps (GSQ joint grid assignment), with BARQ balancing: per-codebook usage counts over the batch, an entropy/dead-code penalty pushing usage toward uniform, and codebook re-initialization of dead entries from the highest-residual vectors.
  - Loss: held-out-consistent reconstruction KL/rel-MSE against the teacher layer output + `1e-3 * anchor` on scales/codebooks.
  - Per-layer kept only if the held-out val loss on cal21.pt drops; else rollback to the exact P4 tensors.
- Exact commands:
  - Smoke (mandatory gate, layers 18:20): `~/bcq/.venv/bin/python tests/step22/gsq_rft.py --qdir alloc_v4a_cal4a_u8-step11b --corpus ~/bcq/work-cal4a/cal21.pt --tag step22smoke --layers 18:20 --steps 40 --bs 1 --seq 512 --out artifacts/bcq-roadmap/2026-12-16-r1/step-2.2/`
  - Full (only if smoke passes): same with `--layers 0:40 --steps 40 --tag step22gsq`.
  - Eval: `code/bcq_eval6.py` on the candidate qdir vs `~/bcq/eval6/v4a_cal4a_u8alloc.kl`, `tests/eval6/ci.py --min-delta 0.005`, prose PPL from the report, resident size from the packed qdir.
- Smoke gate (all four required, numbers recorded in `gsq_smoke.json`):
  a) Non-zero gradient norms on BOTH codebook/grid parameters and `u8` scales (no dead STE, no bf16 underflow).
  b) Zero NaN/Inf in loss, grads, and dequantized weights.
  c) Peak VRAM **< 9.5 GiB** by both `torch.cuda.max_memory_allocated` and `nvidia-smi`.
  d) Measurable drop in held-out val reconstruction/KL loss on cal21.pt (val after < val before).
  - Same OOM/NaN/dead-gradient failure twice -> mark BLOCKED with diagnostics and stop.
- APPROVE Gate: full 40-layer run completes with per-layer rollback, eval6 assistant KL improves by `|Δ| >= 0.005` with paired 95% CI excluding 0 (correct direction), prose PPL not regressing outside its CI, packed resident < 12.0 GiB, codebook entropy not collapsed (no dead-codebook collapse), and pass@1 (BC-250, only if eval6 passes) not regressing.
- REJECT Gate: smoke gate fails; or eval6 CI includes 0 / |Δ| < 0.005; or held-out generalization regresses (DRQ failure mode); or codebook utilization collapses; or memory violated. Prune candidate qdir/ck immediately on rejection.

## STATUS: in progress
