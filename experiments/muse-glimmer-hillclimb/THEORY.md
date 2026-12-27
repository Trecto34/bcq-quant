# Theoretical Ceilings: Muse-Glimmer-1.5-30B BCQ

## Model Inventory (`packed_muse_glimmer_11p1g_bkt`)

- **Architecture:** Muse-Glimmer-1.5-30B dense SwiGLU (`H=6656`, `I=19968`, `L=52`, `n_q=32`, `n_kv=2` [GQA-16], `head_dim=128`, `V=202048`)
  - Attention pattern: 39 sliding-window (`SWA=2048`, RoPE `theta=500000`) + 13 global full-attention (NoPE, every 4th layer `il % 4 == 3`)
  - Gated attention (`attn_gate`, `sigmoid_mul`), weightless QK-RMSNorm (`qk_scale=3.87`), 4 pre-added CenteredRMSNorms, logit softcap `20 * tanh(x * 0.196116 / 20)`
- **Weight bytes read per decode token (exact from `bcq.json`):**
  - 52 transformer layers: **10.9704 GB** (`10.2169 GiB`)
    - `pv3`: **6.9462 GB** (`6.4692 GiB`) — 63.3% of layer bytes
    - `nf4b` (layers): **3.4476 GB** (`3.2108 GiB`) — 31.4% of layer bytes
    - `q6r`: **0.3966 GB** (`0.3694 GiB`) — 3.6% of layer bytes
    - `q8r` (layers K/V): **0.1800 GB** (`0.1676 GiB`) — 1.6% of layer bytes
  - Bucketed `lm_head`: **0.9115 GB** (`0.8489 GiB`) = `0.4430 GB` hot `q8r` (65,536 rows) + `0.4685 GB` cold `nf4b` (136,512 rows)
  - Raw norms: **0.0056 GB** (`5.56 MB`)
  - **Total weights per decode token:** **11.8875 GB** (`11.0711 GiB`)
- **Active linear parameters:** `26.509 B` total (`25.164 B` in 52 layers + `1.345 B` in `lm_head`)
- **KV cache (F16 K & V, `2 * 2 * 128 * 2 = 1024 B/tok/layer`):**
  - `ctx = 512`: `27.26 MB` (`0.23%` of weights)
  - `ctx = 2304`: `112.46 MB` (`0.95%` of weights; 39 SWA layers capped at 2048)
  - `ctx = 4096`: `136.31 MB` (`1.15%` of weights; 39 SWA × 2048 + 13 full × 4096)

## Measured Hardware

| Device | Measured Bandwidth | Measured Compute | Usable Memory | Notes |
|---|---:|---:|---:|---|
| **AMD BC-250** (RADV GFX1013, 40 CUs, unified GDDR6) | **437.5 GB/s** seq peak (**324–350 GB/s** practical dense GEMV) | **16.4 TFLOPS** FP16 peak (**8.2 TF** @ 50% MFU, no matrix cores) | 14.84 GiB UMA | `192.168.3.50`, 0.186 ms LAN RTT |
| **NVIDIA RTX 3080** (SM 8.6, 68 SMs, 320-bit GDDR6X) | **676.1 GB/s** D2D copy (512 MiB; **~550–600 GB/s** practical GEMV) | **94.0–106.4 TFLOPS** FP16 TC (FP32 acc); **18.0–18.9 TFLOPS** FP32 | 9.64 GiB VRAM (~8.8 GiB free) | PC host, CUDA 13.5 / Vulkan |

## Decode Ceilings (c1, lossless, no speculation)

### 1× AMD BC-250

| Context | Weights + KV | Peak (437.5 GB/s) | Practical (350 GB/s) | Practical (324 GB/s) | Baseline |
|---:|---:|---:|---:|---:|---:|
| 512 | 11.915 GB | 36.72 t/s | 29.38 t/s | 27.19 t/s | 21.20 t/s |
| 2304 | 12.000 GB | 36.46 t/s | 29.17 t/s | 27.00 t/s | 18.45 t/s |
| 4096 | 12.024 GB | 36.39 t/s | 29.11 t/s | 26.95 t/s | 16.74 t/s |

### Distributed PC GPU [0, cut) + BC-250 [cut, 52) (`ctx=4096`, `--f16-wire`, 0.35 ms LAN)

| Cut | PC VRAM | BC-250 Mem | Peak (676 / 437.5 GB/s) | Practical (550 / 330 GB/s) | Baseline |
|---:|---:|---:|---:|---:|---:|
| 34 | 6.78 GiB | 4.42 GiB | 45.55 t/s | 35.78 t/s | — |
| 38 | 7.51 GiB | 3.68 GiB | 46.92 t/s | 37.05 t/s | 28.90 t/s (short ctx) |
| 40 | 7.89 GiB | 3.30 GiB | 47.65 t/s | 37.74 t/s | — |
| 42 | 8.27 GiB | 2.93 GiB | 48.40 t/s | 38.45 t/s | — |

## Prefill Ceilings (cold prompt)

- Linear FLOPs/tok (52 layers): `50.33 GFLOPs`
- Attention FLOPs/tok: `0.22 GF` (`L=512`), `0.87 GF` (`L=2048`), `1.42 GF` (`L=4096`)
- Total FLOPs/tok: `50.55 GF` (`L=512`), `51.75 GF` (`L=4096`)

| Target | `L=512` Peak / Practical | `L=4096` Peak / Practical | Baseline |
|---|---:|---:|---:|
| **1× BC-250** (16.4 TF FP16) | 324.5 / 162.2 t/s (63% MFU already seen: 206 t/s) | 316.9 / 158.5 t/s | 206.0 (`L=512`) / 134.2 (`L=4096`) |
| **Dist RTX3080 [0,38) + BC-250 [38,52)** (Vulkan SIMT) | ~410 / ~290 t/s | ~400 / ~280 t/s | 276.6 (`L=538`) |
| **Dist RTX3080 CUDA TC [0,38) + BC-250 [38,52)** | ~900+ t/s (BC-250 14 layers = ~1.35 ms/tok → ~740 t/s bottleneck!) | ~700–850 t/s | — |

**Key ceiling insight for Distributed Prefill:** With CUDA Tensor Cores on RTX 3080 (`[0,38)`), RTX prefill for 38 layers drops from `~1432 ms` (Vulkan SIMT) to `~200–350 ms`, making BC-250's 14 layers (`~513 ms`) the bottleneck unless we also optimize BC-250's attention/GEMM AND push `cut` higher (e.g. `cut=40..42`)!
