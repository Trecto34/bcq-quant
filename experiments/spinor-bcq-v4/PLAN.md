# Spinor-BCQ v4 + QAD-Guided Cold-Expert Pruning Plan (`Qwen4-35B-A3B`)

**Goal:** Reach **`Q5_K_M`–`Q6_K` quality** (`eval6` assistant KL `≤ 0.010–0.015`, WikiText-2 PPL `~6.56–6.58` vs BF16 `6.543`) inside the existing **`12.43 GiB` BCQ-M** (or `11.81 GiB` BCQ-S) footprint at `~100+ t/s` decode on the AMD BC-250.

---

## Verified Experimental Foundation (2026-12-30, RTX 3080)

Tested apples-to-apples against production BCQ v3 (`WHT-32 + gauss_codebook + u8 scales + GPTQ + 3-pass flip_refine`) on Layers 0 and 3 of `~/bcq/src` (`Qwen4-35B-A3B`, 16 experts hot→cold, held-out `eval` from `~/bcq/work-cal4a/corpus.pt`):

| Method (all `0.000` extra bytes vs BCQ v3 `u8`) | L0 `gate_up` (`pv2`/`pv25`/`pv3`) | L0 `down` (`pv2`/`pv25`/`pv3`) | L3 `gate_up` (`pv2`/`pv25`/`pv3`) | L3 `down` (`pv2`/`pv25`/`pv3`) |
| :--- | :---: | :---: | :---: | :---: |
| 0-shader math (`2x2mahal` + `actord` + `all-k flip`) | `-1.19% / -1.11% / -1.34%` | `-2.47% / -2.31% / -3.14%` | `-1.20% / -1.26% / -1.43%` | `-2.07% / -2.22% / -2.43%` |
| **`3s_O2_32_orb`** *(3-bit tight scale + 32 `O(2)` + Orbit-CB)* | `-10.86% / -13.47% / -14.34%` | `-11.95% / -15.63% / -17.05%` | `-12.47% / -15.44% / -16.05%` | `-13.83% / -17.05% / -17.59%` |
| **`2s_GL2_64_em`** *(2-bit tight scale + 64 Joint-EM `GL(2)`)* | **`-11.06% / -14.08% / -14.49%`** | **`-13.04% / -16.66% / -17.47%`** | **`-13.03% / -16.12% / -16.51%`** | **`-14.51% / -17.94% / -18.60%`** |

Key ruled-out paths (do not re-litigate):
* **Cross-expert linear redundancy:** Measured on L0/L3/L20 (`256` experts): mean explains `0.39%–0.53%`, avg max cosine `0.024`. Experts are ~99.5% mutually orthogonal.
* **Poincaré-ball 2D curvature codebook (`c > 0`):** Converged to `c = 0.0` on all 8 cells (WHT-32 already Gaussianizes pairs).
* **Learned block-32 rotations (`larmor_b32` / `so32_polar`):** Hurt L0 (`+0.2%..+1.2%`), marginal on L3 (`-0.3%..-0.9%`). Keep WHT-32.
* **Empirical WHT-32 scale support:** 99.9% of `s_g / s_row` sits in `[0.64, 1.0]` (median `0.91`), freeing 5–6 bits of each `u8` scale byte for per-group 2×2 Spinor transforms.

Scripts & raw JSON: [spinor_bcq_math_breakthrough.py](file:///home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/spinor_bcq_math_breakthrough.py), [spinor_bcq_math_breakthrough.json](file:///home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/spinor_bcq_math_breakthrough.json).

---

## Phase 1 — Hardware Speed Gate (NEXT STEP, Local, ~30 min)

**Goal:** Prove the 2-accumulator Spinor `u8` inner loop keeps decode throughput flat on the AMD BC-250 (`gfx1013`) and RTX 3080 before touching the 40-layer pipeline.

1. Add a `SPINOR_O2_32` (`3s_O2_32_orb`) and `SPINOR_GL2_64` (`2s_GL2_64_em`) variant to [bcq_gemv.comp](file:///home/trecto/bcq-quant/bench/bcq_gemv.comp):
   * Inner loop adds 1 packed `f16vec2` FMA per pair: `b = fma(v, xv.yx, b)`.
   * Group end (once per 128 weights):
     * `3s_O2_32_orb`: unpack 3-bit tight scale + 4-bit angle (16 `(cos, sin)` constants in registers) + 1-bit reflection; combine `scale * (c*(a.x ± a.y) + s*(b.x ∓ b.y))`.
     * `2s_GL2_64_em`: unpack 2-bit tight scale + 6-bit index into 512-byte constant LUT `M[64][4]`; combine `scale * (M00*a.x + M11*a.y + M01*b.y + M10*b.x)`.
2. Run `bcq_bench` on BC-250 at Qwen4 shapes (`1024×2048` `gate_up`, `2048×512` `down`) for `pv2`, `pv25`, `pv3`.
3. **Pass Gate:** Effective bandwidth `≥ 95%` of current `pv2`/`pv25`/`pv3` (`≤ 5%` decode slowdown). Pick `3s_O2_32_orb` vs `2s_GL2_64_em` (or joint 256-entry `u8` `GL(2)` LUT with slot `0` = dead-zero) based on speed/error trade-off.

---

## Phase 2 — Spinor-BCQ v4 Full 40-Layer PTQ Proof (Local RTX 3080, ~1–2 hours)

**Goal:** Ship and verify the zero-extra-byte Spinor-BCQ v4 format on full 40-layer `Qwen4-35B-A3B` BEFORE renting cloud GPUs.

1. Wire into [bcq_codecs.py](file:///home/trecto/bcq-quant/code/bcq_codecs.py) & [bcq_quant.py](file:///home/trecto/bcq-quant/code/bcq_quant.py):
   * Exact $2\times 2$ Mahalanobis Block-GPTQ (`exact_2x2=True`).
   * Pair `act-order` enabled on `down_proj` only (disabled on `gate_up_proj`).
   * `all-k` `flip_refine` + 1-pass full-Hessian $M_a$ group-transform re-selection.
   * Precomputed synthetic Orbit-K-Means Spinor codebooks + winning `u8` scale/transform packing.
   * Optional: wire `fisher_hout_16.pt` cross-layer sensitivity into P3 `alloc`.
2. Run full 40-layer P4 GPTQ on `Qwen4-35B-A3B` (`bcq-m` and `bcq-s` presets) and pack v4 container.
3. Wire the ~20-line v4 decode path into `PreonStar` (Vulkan + CUDA `p36_cuda.cu`, backward-compatible with v3 packs).
4. **Pass Gate:**
   * Full 40-layer `eval6` assistant KL drops: `BCQ-S` `0.0631 → ≤ 0.056`, `BCQ-M` `0.0539 → ≤ 0.047` (exact same file sizes).
   * BC-250 `p36-bench` decode stays within `≤ 3%` of v3 (`~95–100 t/s` MTP off, `~135–143 t/s` MTP on).

---

## Phase 3 — Saved Plan: Cold-Expert Pruning & VRAM Reinvestment Design (Later)

**Goal:** Reclaim **`~2.5–3.0 GiB`** of resident expert VRAM from cold experts with minimal domain loss, and reinvest into **`pv3` + `nf4b`** on the surviving active experts (`2.8 bpw → ~3.8–4.0 bpw`).

### Key Risk Identified from `~/bcq/work-cal4a/stats/layer*.pt`
* Out of the 64 coldest *overall* experts per layer, **37/64 are above median on at least 1 of the 6 domains** (domain 3 reaches up to 17.1% mass in them).
* Naive global pruning will noticeably hurt out-of-distribution niche domains.

### Pruning Strategy (Per-Layer, Multi-Domain Aware)
1. **Score every expert `(L, e)` by worst-case domain importance** (not unweighted total mass):
   * Compute `score(L, e) = max_{d in target_domains} (mass_d[L, e] * sqrt(imp_gu[L, e] + imp_dn[L, e]))` (weighted by user's priority domains: e.g. chat, code, reasoning, docs, plus a floor weight on multilingual so it isn't wiped out).
2. **Adaptive per-layer pruning ratio** (not uniform 25% per layer!):
   * Layers with sharp routing skew prune up to 35% of experts; flatter layers prune only 10%–15%. Target global average **~25%–30% pruned** (`~180–192` surviving experts/layer on average, or padded/packed via BCQ's per-layer expert table).
   * *Alternative soft-tier option to A/B against hard pruning:* keep pruned experts in a **1.0 bpw** binary+Spinor tier (~0.9 GiB instead of 0 GiB) vs hard-delete (0 GiB, router logits masked to $-\infty$ and dropped from router matrix).
3. **Reinvest reclaimed `~2.5–3.0 GiB` via P3 knapsack (`alloc`):**
   * Upgrade surviving active experts from `pv2`/`pv25` → **`pv3` (3.125 bpw) + `nf4b` (4.125 bpw) + Spinor `GL(2)`**, targeting **`~3.8–4.0 bpw`** average at the exact `12.43 GiB` BCQ-M budget.
4. **Update router & expert table:**
   * Remove pruned expert rows from `mlp.gate.weight` (zero wasted router compute, exact `PreonStar` compatibility once `num_experts_per_layer` or masked zero-weight rows are supported).

---

## Phase 4 — Saved Plan: Cloud End-to-End Logit Distillation (QAD) (Later, ~6–12h on 1× H100/H200)

**Goal:** Recover all pruning + quantization loss in logit space so the pruned `12.43 GiB` Spinor-BCQ v4 model hits **`Q5_K_M`–`Q6_K`** (`assistant KL ≤ 0.010–0.015`, `WikiText-2 PPL ~ 6.56–6.58`).

1. **Pre-cache BF16 teacher top-64 logprobs (~1–2h on 1× H100/H200):**
   * Assemble **30M–80M tokens** covering chat/agent/tools, code, math/reasoning, long docs, and multilingual (specifically including domains touched by pruned experts so the router learns clean fallback paths!).
   * Save top-64 logprobs + indices per token on local NVMe (avoids holding 70 GB BF16 teacher in VRAM during student training!).
2. **Stage 4A — Router + Trunk Warmup (~10M tokens, fast):**
   * Freeze quantized expert codes; train **only** `mlp.gate` (router), `q8r` trunk (`attn`, `gdn`, `shared_expert`, `hc`, `norms`), `u8` scales, and `GL(2)` transforms using `KL(p_teacher_top64 || p_student)`.
   * Purpose: immediately heal router traffic redistribution after cold-expert pruning without destabilizing expert weights.
3. **Stage 4B — Full STE-QAT + Spinor-BCQ Joint QAD (~30M–70M tokens):**
   * Unfreeze active expert latent weights under Straight-Through Estimator (STE) against the Spinor-BCQ `pv3`/`nf4b` quantizer (updating latent FP32 weights with cosine LR, keeping `u8` scales & `GL(2)` transforms synchronized).
   * Periodically run held-out `eval6` KL + WikiText-2 PPL + niche/multilingual canary checks so we catch any niche degradation early.
4. **Final Pack & BC-250 Qualification:**
   * Re-pack final QAD checkpoint into native **Spinor-BCQ v4** (`12.43 GiB`), run `verify-pack`, and run full `p36-eval` (`eval6`, `hard-smoke`, WikiText-2, NIAH 32K–123K) + `p36-bench` on BC-250.
   * **Target Gate:** Assistant KL `≤ 0.015` (stretch `≤ 0.010`), WikiText-2 PPL `≤ 6.58`, zero regression on decode speed (`~100 t/s` MTP off, `~140 t/s` MTP on).
