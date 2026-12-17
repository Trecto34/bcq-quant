# Step 2.2 — Memory-Safe RFT + BARQ + GSQ-Style Joint Grid/Scale Recovery on `cal21.pt` — OUTPUT

## Result: REJECTED at the eval6 gate (candidate ran, no memory failure)

## Runs (all sequential)
1. Smoke gate, layers 18:20 (`gsq_smoke.json`): **PASSED** all four checks -- 2/2 kept, non-zero grads (cb 1.5e-3/4.6e-4, theta 2.6e-3/2.0e-3, nf4b levels 1.9e-3/5.9e-4), 0 NaN, peak 8.28 GiB torch / 9.18 GiB nvidia-smi (<9.5), val 0.019334->0.019055 and 0.051851->0.051537.
2. Earlier 40-layer attempts (seq 512, then seq 256 twice) OOM'd at `lm.install_layer` -- see the "Attempt 3" section below.
3. After the evict fix (Option 2, no prefetch + dropping the layer's autograd roots/holds), full 40 layers at seq 256 completed in **~21 min**: **38/40 layers kept** (all but L6 and L38), mean held-out val relative improvement **0.59%**, 0 NaN, max torch peak **7.14 GiB**, max nvidia-smi peak **9.63 GiB**.

## Gate numbers
- Baseline `v4a-cal4a-u8`: assistant KL **0.061921** (CI [0.057055, 0.067049]), all-6 0.2996, WikiText-2 PPL 6.761856.
- Candidate: assistant KL **0.0628**, paired A-B **-0.0008**, 95% CI **[-0.0023, +0.0007]** -> **noise**, |Δ| < 0.005 gate, CI includes 0. All-6 KL 0.2979, prose PPL 6.752 (baseline 6.762, within its CI).
- pass@1: **not run** (eval6 did not clear the gate).

## Format check (zero-shader BCQ v3.0)
- The candidate keeps the baseline's exact allocation, codecs, tensor shapes and container layout; only tensor VALUES change. `codes` stay uint8 and `scales` f16 (what the runtime reads); codebooks are saved f16, which `bcq_pack.py` casts to f16 anyway; `norms` entries are 1-D weights read by the loader. One incompatible detail found and handled: `apply_q` in `code/bcq_eval6.py` did not know the `norms` key that P5-style checkpoints carry (KeyError) -- it now applies them via `set_param`.
- Resident size: the container is byte-identical in size to the baseline (same allocation), i.e. **11.978 GiB < 12.0 GiB**; no full pack was run because the candidate was rejected.

## Artifacts
- `ab_step2_2_eval.json`, `candidate_eval6.kl`, `candidate_eval6.report.md`, `candidate_ci.json`, `candidate_eval6.log`, `gsq_smoke.json`, `gsq_full4.log`, `gsq_diag*.log`
- Code: `tests/step22/gsq_rft.py`, `apply_q` norms handling in `code/bcq_eval6.py`
- Pruned: `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b_step22gsq4` (19G) and the diagnostic dirs.

## Attempt 3 (round 2, before the evict fix) -- OOM
- Leak fixes tried: dropping QT modules/optimizer/norms between layers, `expandable_segments:True`, dropping the autograd roots and `ghold`/`vhold`. After the final fix the boundary allocation before `load_layer` fell to **0.02 GiB** (was ~5.4 GiB), which is what unblocked the 40-layer run.
