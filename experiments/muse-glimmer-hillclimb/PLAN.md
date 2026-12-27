# Muse-Glimmer-1.5-30B BCQ Inference Hill-Climb Plan & Log

## Target
- **Model:** Muse-Glimmer-1.5-30B BCQ (`packed_muse_glimmer_11p1g_bkt`, `3.488 bpw`, `11.07 GiB` weights)
- **Engine:** PreonStar (`p36` / `p36-bench` / `p36-stage --muse-glimmer`)
- **Deployments:**
  1. `1× AMD BC-250` (RADV GFX1013, 40 CUs, 14.84 GiB UMA, portable Vulkan)
  2. Distributed `PC GPU (RTX 3080 10 GiB) + AMD BC-250` (`p36-stage --muse-glimmer --f16-wire`, both portable Vulkan AND opt-in portable CUDA `--cuda`)
- **Constraints:** `ctx = 4,096` stable, lossless only (exact golden parity + greedy equivalence + needle retrieval).

## Experiment Log

| Lever | Change | Target | Measured Effect | Parity / Gate | Decision |
|---|---|---|---|---|---|
| Baseline | Unoptimized Vulkan (`bcq_mg_attn`, FP64 `rms_norm`, `pv3`, `nf4b`, sync prefill) | 1× BC-250 & Dist `cut=38` | 1× BC-250 `p36-bench` (`n=64`): `ctx=512` `203.9 / 20.46 t/s`, `ctx=2304` `161.4 / 18.15 t/s`, `ctx=4096` `128.2 / 16.57 t/s`. Dist Vulkan `cut=38`: `481` `244.8 / 25.90 t/s`, `3584` `290.5 / 19.78 t/s`. | Golden `10/10` | Baseline |
| Lever 1 | Portable GQA-16 shared-KV `bcq_mg_attn.comp` (8 wave32s × 2 Q heads, `BK=16` LDS) + Split-K `bcq_mg_attn_combine.comp` | All Vulkan GPUs | `ctx=4096` attn `11.83 → 3.27 ms/tok` (3.6×). 1× BC-250 `ctx=512` TG `20.46 → 21.57 t/s`, `ctx=4096` PP `128.2 → 139.7 t/s`. Dist `481→3584` penalty `+11.95 → +0.98 ms/tok` (12.2× reduction). | Golden `16/16` PASS | **ACCEPTED** |
| Lever 2 | Portable FP32 `vec4` register-cached `bcq_rms_norm.comp` + fused `bcq_mg_post_add_pre_norm.comp` (`313 → 106` dispatches/tok, eliminates FP64 norms) | All Vulkan GPUs | BC-250 norm+add `5.25 → 1.00 ms/tok`. 1× BC-250 `ctx=512` TG `21.57 → 23.71 t/s` (+9.9%). Dist `cut=30` TG `25.17 → 28.20 t/s`. | Golden `16/16` PASS | **ACCEPTED** |
| Lever 3b | `bcq_dense.comp` `pv3` `WG_X=64` | Vulkan | 1× BC-250 `ctx=512` TG `24.04 → 23.76 t/s` (−1.2%). | — | **REJECTED** |
| Lever 3c | `bcq_dense.comp` `pv3` `subgroupShuffle(cb_a/cb_b)` + 2-way pipeline | Vulkan | 1× BC-250 `ctx=512` TG `24.04 → 22.87 t/s` (−4.9%, VGPR occupancy drop). | — | **REJECTED** |
| Lever 3d | `bcq_dense.comp` `pv3` `shared uint sh_cb_pv3[64]` + 1-way low-VGPR + `f16vec2` FMA | All Vulkan GPUs | `bcq_dense_pv3` `25.58 → 24.33 ms/tok` (`271.5 → 285.5 GB/s`). 1× BC-250 `ctx=512` TG `23.71 → 24.07 t/s`. | Golden `16/16` PASS | **ACCEPTED** |
| Lever 4 | Streaming `f16vec2` FMA in `nf4b` `BM==1` (`bcq_dense.comp`) + `sh_cb_pv3[64]` in `bcq_dense_pv3_mm.comp` | All Vulkan GPUs | Final 1× BC-250 clean 3-run medians: `ctx=512` `206.9 / 24.26 t/s` (+18.6% TG), `ctx=2304` `178.5 / 21.97 t/s` (+21.0% TG), `ctx=4096` `160.6 / 20.84 t/s` (+25.8% TG, +25.2% PP). | Golden `16/16` (`max_diff=0.00713`) PASS | **ACCEPTED** |
| Lever 5 | Async 1-in-flight chunk-pipelined prefill in `src/p36_stage_mg.inc` | Distributed `p36-stage` | Overlaps coordinator chunk `i+1` with worker chunk `i`. Worker prefill wait at 3,593 tok cut `~2.1s → 0.5–0.6s`. Dist Vulkan `cut=36` 3-run medians: `491` `296.4 / 29.24 t/s`, `3593` `371.4 / 28.06 t/s` (+41.9% TG, +27.9% PP). | Golden `16/16` (`max_diff=0.01078`) PASS | **ACCEPTED** |
| Lever 6a | Opt-in portable CUDA SM 7.5+ backend (`--cuda` / `--cuda-dev N`, `src/p36_mg_cuda.cu`, `WITH_CUDA=1`): native BCQ GEMV + strip-dequant `cublasGemmEx` FP16 Tensor Core prefill + fused norms + GQA-16 Split-K FlashAttention + bucketed `lm_head` (both coordinator & worker) + fix `p36_engine_prefill_chunk` & skip Vulkan init | NVIDIA CUDA GPUs | 1-layer prefill `M=256`: `7.25–7.67 ms` (`>1,100 t/s` local); 1-layer decode `M=1`: `0.775 → 0.618 ms`. | Golden `16/16` PASS | **ACCEPTED** |
| Lever 6b | CUDA `pv3` decode hill-climb: compact `sh_cb[64]` (256 B, frees L1), 2-row-per-warp (`b128`), fused `mgate+mup+SwiGLU` (`549 GB/s`), deterministic 3-slice contiguous split-K `mdown` fused into `k_post_add_pre_norm` (`512 GB/s`), `q8r` `blk=64` | NVIDIA CUDA GPUs | 1-layer decode `0.618 → 0.507 ms`. End-to-end RTX 3080 local decode `0.434 ms/layer` (`~485 GB/s`, 72% of D2D copy ceiling). | Golden `16/16` PASS | **ACCEPTED** |
| Lever 6c | Distributed `--cut` sweep (`34`, `36`, `37`, `38`) checking peak VRAM for zero spill | Dist RTX 3080 + BC-250 | `cut=38` spilled (~9389 MiB -> `19.1 ms` local). `cut=37` CUDA (`9096 MiB`, zero spill) achieved new best 3-run medians: `491` **`493.1 / 32.76 t/s`** (+101% PP / +26.5% TG), `3593` **`591.7 / 31.18 t/s`** (+104% PP / +57.6% TG). | All 5 gates PASS | **ACCEPTED** |

## Status / Plateau
- **1× AMD BC-250:** Reached `24.26 t/s` (`ctx=512`) and `20.84 t/s` (`ctx=4096`) — **~79% of measured practical GEMV bandwidth (`324–377 GB/s`)**; further `pv3` shader micro-optimizations (`WG_X=64`, `subgroupShuffle+2-way`) regressed due to VGPR pressure.
- **Distributed CUDA (`cut=37`) + BC-250:** Reached `32.76 t/s` (`491` tok) and `31.18 t/s` (`3593` tok) with **591.7 t/s** prefill. RTX 3080 decode kernels run at **75–96% of measured `676 GB/s` D2D copy ceiling** (`0.434 ms/layer`, `16.05 ms` total) and BC-250 `[37, 52)` + `lm_head` runs at `14.48 ms` (near its practical ceiling). Remaining gap is hardware bandwidth + serial 2-node token roundtrip (`c1`).

## Acceptance Gates Summary
- **Golden parity (`17-tok`, `golden_ref.json`):**
  - 1× BC-250: `10/10` top-10, `16/16` top-16, `max_diff=0.00713`, `mean_diff=0.00480` — **PASS**
  - Dist Vulkan (`cut=36`): `10/10` top-10, `16/16` top-16, `max_diff=0.01078`, `mean_diff=0.00296` — **PASS**
  - Dist CUDA Coordinator (`cut=37`): `10/10` top-10, `16/16` top-16, `max_diff=0.00695`, `mean_diff=0.00292` — **PASS**
  - Dist CUDA Worker (`BC-250 [0,37) → PC CUDA [37,52) + lm_head`): `10/10` top-10, `16/16` top-16, `max_diff=0.01109`, `mean_diff=0.00554` — **PASS**
- **Greedy equivalence (`temp=0`, 64 tok):** 100% character-for-character identical across 1× BC-250, Dist Vulkan `cut=37`, and Dist CUDA `cut=37` — **PASS**
- **Needle retrieval (`ctx=4096`, 3 unique vault codes):**
  - ~50% (`1,887` tok): 3/3 verbatim on both 1× BC-250 and Dist CUDA `cut=37` — **PASS**
  - ~97% (`3,880 + 96 = 3,976 / 4,096` tok): 3/3 verbatim (`ORBIT-7492`, `QUARTZ-3815`, `COBALT-9204`) and character-identical on both 1× BC-250 and Dist CUDA `cut=37` — **PASS**
