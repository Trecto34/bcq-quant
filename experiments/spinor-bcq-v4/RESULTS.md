# Spinor-BCQ v4 (`2s_GL2_64_safe`) — Verified 40-Layer Results (`Qwen4-35B-A3B`)

**Date:** 2026-12-30  
**Hardware:** RTX 3080 10 GB (`sm_86`)  
**Allocation:** Exact production BCQ-M (`alloc_v4b_step23r_12p43g.json`, `12.43 GiB` resident, **0.000 extra bytes**)

## 1. Full 40-Layer Held-Out KLD (`ref_top64.pt`, 32 × 1024 eval tokens)

Production BCQ-M baseline (`~/bcq/work-cal4a/q_alloc_v4b_step23r_12p43g-step23r/kld.json`, FP16 scales during P4) vs. **Spinor-BCQ v4** (`receipts/kld_bcqm_spinor_v4.json`, exact packed 2-bit Spinor `u8` scales applied *before* GPTQ):

| Metric / Domain | Prod BCQ-M (`12.43 GiB`) | **Spinor-BCQ v4 (`12.43 GiB`, `0` extra B)** | KLD Delta | Top-1 Agreement |
| :--- | :---: | :---: | :---: | :---: |
| **Overall KLD** | `0.13870` | **`0.12027`** | **`-13.29%`** | `88.04% →` **`88.92%`** (`+0.87%`) |
| **Non-chat KLD** | `0.10116` | **`0.08850`** | **`-12.52%`** | `89.25% →` **`90.05%`** (`+0.79%`) |
| **P99 Tail KLD** | `1.9290` | **`1.7081`** | **`-11.45%`** | — |
| `chat_agent` | `0.25133` | **`0.21557`** | **`-14.23%`** | `84.41% →` **`85.52%`** (`+1.11%`) |
| `code` | `0.11621` | **`0.10566`** | **`-9.08%`** | `91.06% →` **`91.46%`** (`+0.40%`) |
| `docs_local` | `0.05722` | **`0.05123`** | **`-10.48%`** | `89.81% →` **`90.04%`** (`+0.23%`) |
| `reasoning` | `0.03885` | **`0.03169`** | **`-18.43%`** | `94.12% →` **`94.71%`** (`+0.59%`) |
| `multilingual` | `0.12438` | **`0.10560`** | **`-15.10%`** | `86.54% →` **`87.75%`** (`+1.21%`) |
| `wiki_en` | `0.15664` | **`0.13605`** | **`-13.14%`** | `82.98% →` **`84.62%`** (`+1.64%`) |

* Wins **6/6 domains** and **30/32 held-out eval rows**.
* Runtime: ~95–105s/layer on RTX 3080 (`fp=1` `gate_up`, `fp=2` `down`).

## 2. Spec Summary (`2s_GL2_64_safe`, 0 Extra Bytes Inside `u8`)
* **Scale byte (`u8`, 1 per 128-weight group):**
  * Bits `0..1`: 2-bit tight scale index into `[0.65, 0.79, 0.90, 1.00] * s_row` (exploiting WHT-32 empirical support where 99.9% of `s_g / s_row` sits in `[0.64, 1.0]`).
  * Bits `2..7`: 6-bit index into 64-entry `GL(2, R)` Spinor matrix LUT (`512 B` constant table): `M[0] = 0` (exact dead-group slot), `M[1] = 0.48 * I_2` (low-tail slot `0.31..0.48 * s_row`), `M[2..63]` = 62 Joint-EM `GL(2, R)` matrices trained purely on synthetic `N(0,1)` 64-pair groups.
* **Codebooks:** Synthetic Orbit-K-Means Spinor 2D codebooks for `pv2`/`pv25`/`pv3` (model-agnostic, zero calibration/eval leakage).
* **Quantizer upgrades:** Exact $2\times 2$ Mahalanobis Block-GPTQ (`e0^2 + e1^2`), pair `act-order` on `down_proj` only, group-hoisted `flip_refine`.

## 3. CUDA Decode Speed Gate (`bench/spinor_cuda_bench.cu`, RTX 3080 `sm_86`)
* **0 register spills** (`0 B stack/spill`), identical register count (`40` regs for `pv25` base, `3s_O2_32`, `2s_GL2_64`; `46–47` vs `48` for `pv2`).
* Raw GEMV bandwidth: `94.6%–95.3%` on `pv2`, `92.5%–93.1%` on `pv25` (~`2%–3%` end-to-end decode delta).
