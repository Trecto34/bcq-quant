# BCQ quant speedup — implementation roadmap

Branch `perf/quant-speedup`, worktree `/home/trecto/bcq-quant/.worktrees/perf-quant` (off `main` @ 756e55c).
Runs on the quant box: RTX 3080 10 GB, `~/bcq/.venv` (torch 2.15.0+cu132), `~/bcq/src` (Qwen4-35B-A3B),
work dir `~/bcq/work-cal4a`, alloc `alloc_v4a_cal4a_u8`, P4 pack `q_alloc_v4a_cal4a_u8-v4u8`.

**Code base caveat (Phase 0 finding).** `~/bcq/code/bcq_quant.py` (14 dez) is ahead of `main` but
inconsistent: it calls `C.OPT[...]`, `quant_tensor(..., u8=...)`, and argparse flags `--pair-exact
--actorder --refit-scales --cap --prior-layer --damp-floor --damp-num` that `bcq_codecs.py` and the parser
do not have. It does not run. `main` is self-consistent, so all phases work on `main` code. The u8 pack
format is reachable from `main` via `--scales u8` (`C.u8_scales`). If the live levers are needed later,
they must be re-applied from the queue scripts, not from `~/bcq/code`.

## Invariants (never change while optimizing)

- `DT = torch.float32` (`BCQ_DTYPE` unset), `torch.backends.cuda.matmul.allow_tf32 = False`,
  `torch.backends.cudnn.allow_tf32 = False` — already set at `code/bcq_quant.py:76-78`.
- `--calib-rows` 64 / `--calib-len` 2048 / `--eval-len` 1024, `--seq` 512, `--rows`, `--epochs`, `--lr`,
  `--bs`, `--bs-train`, `--hchunk`, `--prior` untouched.
- GPTQ codes stay frozen; slowly-tuned things stay tuned the same way (`QT.s0 * theta.exp()`,
  `fp16_round` = `s.half().float()` / `cb.half().float()` / `lv.half().float()`, `C.unrot` identical).
- No new dependency for numbers: stdlib + installed torch only.

## Baseline wall clock (receipts, v3 `allocshort_v2`, pc)

| stage | wall | per layer |
|---|---|---|
| P1 stats | 6.4 min | 8-9 s |
| P2 sense | 10.1 min | 57-70 s per class (8 classes) |
| P3 alloc | 1 s | — |
| P4 gptq | 22.7 min | 32 s |
| P5 polish | 99.4 min | 154 s (2 epochs x 32 steps + val) |
| P6 pack | 1.5 min | 2.0-2.5 s |
| **total** | **~160 min** | |

Quality references: v3 `allocshort_v2` P4 KLD 0.2030 / non-chat 0.1182. This box, `alloc_v4a_cal4a_u8`
P4 40-layer: KLD 0.15247 / non-chat 0.11612 (`work-cal4a/q_alloc_v4a_cal4a_u8-v4u8/kld.json`).
Single-layer (`--layers 0:1`) KLD is not comparable to a 40-layer KLD — the gate for `0:1` is
**old vs new parity**, plus allclose on the packed/dequantized tensors.

## Measured before any edit (synthetic step, real packed `layer00.pt`, 1024 tok, bf16 hidden)

`/tmp/bench_p5.py` (throwaway; numbers repeated here because they redirect Phase 1):

```
per-expert decode inside checkpoint (current P5 fwd)  7166 ms/step  peak 0.65 GiB
one decode per QT chunk, checkpointed                 7470 ms/step  peak 1.39 GiB   -> 0.96x  DEAD
codebooks frozen (no cb grad)                         1225 ms/step
Lookup autograd.Function with bincount grad           1327 ms/step  -> 5.4x, grads match
```

`torch.profiler` on the current path: `indexing_backward_kernel` **84.2% of CUDA time**
(468 calls x 12 ms). Everything else, all sgemms together, 0.6%.

Cause: `QT.forward` does `cb[codes]` — for pv2 that is 2M values gathered out of a **16x2** codebook, so the
backward is 2M atomicAdds into 32 floats. Same for `lv[codes]` on nf4b. Batching the decode does not
touch this, which is why it measures 0.96x.

=> Phase 1's real lever is the **codebook-grad path** (deterministic `bincount` scatter-reduce via a
small `torch.autograd.Function`), not batched decode. Batched decode stays only if the Phase 0 P4/P5
profiles show `QT.forward` forward cost is material (it is not in the numbers above).

---

## Phase 0 — Baseline & single-layer profiler (DONE 2026-12-16)

Everything is in `~/bcq/perf/phase0/`; full numbers in `~/bcq/perf/phase0/baseline_timings.md`.

- `p4_l1/` — profile of `gptq --alloc alloc_v4a_cal4a_u8 --bs 2 --scales u8 --layers 0:1 --tag phase0base`
  (bounded window: first `argsort` -> 8th `quant_tensor` = chunk 0, ~12 s of a 60-61 s layer; peak
  5.81 GiB). Artifacts kept: `q_alloc_v4a_cal4a_u8-phase0base/`, copy `p4_baseline_layer00.pt`
  (verified bit-identical over two runs, 200 tensors).
- `p5_l1/` — profile of `polish --qdir alloc_v4a_cal4a_u8-phase0base --layers 0:1 --rows 8 --val-rows 8
  --epochs 1 --bs 2 --bs-train 2 --seq 512` (layer 61 s, `val 0.00144 -> 0.00136`). Artifact
  `q_...-phase0base_phase0base/`.
- Tooling: `polish --layers A:B` (`code/bcq_quant.py`); `bench/profile_phase.py` (CPU+CUDA profile,
  monkeypatched `record_function` on `QT.forward` / `C.unrot`, writes `timings.txt`, `profile_*_txt`,
  `groups.txt`; `--shapes` opt-in because `record_shapes=True` costs ~24 GB RSS on a full P4 layer).
- **`--layers 0:1` KLD is meaningless** (11.60 / 11.5994): `final_eval` reads `streams.h['eval']`, which
  holds only layer 0's output. The 0:1 gate is artifact parity + wall time + P5 val, not KLD.

Measured results that change the plan:
- P5: `_index_put_impl_` 25.17 s CUDA + `indexing_backward_kernel` 22.09 s = **47 s of 105 s CUDA = the
  codebook-grad scatter** (`cb[codes]` / `lv[codes]` backward). `QT.forward` itself 5.1 s, `unrot` 3.6 s,
  `mm`+sgemms ~14 s, `Memcpy DtoH` 6.6 s (577 calls), `copy_` 10.5 s. So Phase 1 = `_Lookup`, not decode batching.
- P4: `Memcpy DtoH` 2.14 s of 8.79 s CUDA in the window (177 calls, 12 ms avg) + `copy_` 2.44 s;
  `elementwise` 1.02 s (CDU `argmin` 0.30 s / CPU 0.79 s over 5,236 calls = pair-VQ search, `clamp_min_`
  / `sqrt_` 0.5 s CPU each, Cholesky 0.10 s, `solve_triangular` 0.09 s); `gemm` 0.43 s CUDA / 1.59 s CPU.
  `sort` 14.7 ms and `bincount` 0.3 ms — hoisting them is worth ~0.2%, not a phase.
  DtoH comes from `quant_tensor`'s `codes.cpu()` / `sc.cpu()` per expert batch, `Qall[sel] = Q.cpu()`
  per codec-chunk, and `newp.setdefault(proj, Wall.detach().to('cpu', copy=True))` which **eagerly
  copies the whole layer Wall to CPU on every chunk** (setdefault throws it away after chunk 0).

## Phase 1 — P5 `cmd_polish`

1. **Codebook-grad path (primary; 47/105 s CUDA on the real layer, 5.4x on a synthetic step, exact).** Add
   `_Lookup(torch.autograd.Function)`: forward `cb[codes]`, backward deterministic
   `torch.bincount(flat, weights=gv[:, j], minlength=rows)` per output column. Use it for `self.cb` and
   `self.lv` in `QT.forward`. Grads differ from the atomic path only by fp32 summation order.
2. **Pre-stage `[:, :a.seq]` tensors once per layer** (after `tgt = advance(...)`): slice train/val rows
   into contiguous tensors; if `torch.cuda.mem_get_info()` shows room, stage on `lm.dev` for the layer's
   epochs; otherwise pinned host buffers + `non_blocking=True`. Replaces the per-batch `torch.cat([...])`
   in `eval_val` and the epoch loop.
3. **Grouped expert forward + checkpointing — DROPPED as a perf lever.** Phase 0 shows `QT.forward`
   (5.1 s) + `unrot` (3.6 s) out of 105 s CUDA, and batched decode measured 0.96x. Do not add it.
   Pre-staged tensors (item 2) also only removes `torch.cat`/HtoD in `eval_val`, keep it small.
   New item 3: **`Memcpy DtoH` 6.6 s (577 calls)** — find the per-batch output copies in `advance()`
   and `bind()`; if they are `S.h` stores, keep them (crash-safe checkpoints) unless they can be pinned
   and async. Measure before touching.
4. **Do not touch** the `q8r`/`q6r` pre-decode (`trainable=False`, already in place), `bind(r16=...)`,
   revert-on-no-gain, or the fp16-round freeze before `advance(..., 'calib')`.

Gate: `--layers 0:1` old vs new — `torch.allclose` on dequantized expert weights and packed `scales`;
`val_before` / `val_after` and `kld.json` from `final_eval` match the Phase 0 `p5_l1` baseline.
Full-run gate stays 0.2030 / 0.1182 on `allocshort_v2` (and 0.15247 / 0.11612 on this box's v4u8).

## Phase 2 — P4 `cmd_gptq`

0. **Transfer fixes (measured 56% of P4 window CUDA).** make the CPU fp32 copy lazy:
   `if proj not in newp: newp[proj] = Wall.detach().to('cpu', copy=True)` (or `setdefault` with a
   thunk); batch/async the `codes.cpu()` / `sc.cpu()` appends (move after the `bs` loop per
   `quant_tensor` call, already concatenated); avoid `Qall[sel] = Q.cpu()` round-trip when `Q` is only
   needed on CPU for `packed` (keep `Q` GPU-side until the final backward of `advance`). Pin the
   `h_cpu` uploads (`non_blocking=True`) if the host tensors are made pinned at capture time.
1. **Hoist per-batch indexing (measured 0.2% — do it while in there, not as a goal).** Compute `flat`,
   `order = argsort(flat, stable=True)`, `counts = bincount(...)`, `tok_all` once per batch before
   `for e0 in range(0, E, ch):`.
2. **`mlp_cache` residency.** After the Hessian-collection forward (`advance(..., keep=False)`), query
   `torch.cuda.mem_get_info()`; if the largest `Hgu`/`Hdn` chunk plus cache fits, keep `h_gpu` on
   `lm.dev` across chunks; else pinned host + `non_blocking=True`. Frees at the end of the chunk loop.
3. **`empty_cache()` hygiene.** No `empty_cache()` inside the chunk loop; keep it only around the big
   weight swaps (`ex._parameters[proj + '_proj'] = None` -> `set_param`).
4. Untouched: `--hchunk`, `--bs`, `--prior` 256, cold-expert priors, `quant_tensor`/`C.gptq` math.

Gate: `--layers 0:1` old vs new — packed `codes`/`scales` identical (same seeds, same math),
layer time and KLD match the `p4_l1` baseline.

## Phase 3 — System overlap

- Single-worker `ThreadPoolExecutor` prefetching layer `L+1` safetensors -> CPU cast while `L` runs on
  the GPU (one prefetched layer at a time, ~2-3 GB, 32 GB RAM headroom beside `S.h`).
- Offload `torch.save(packed, ...)` / `S.save(L+1)` to the worker, awaiting pending saves before the
  next layer / exit. Keep `lm.unload_layer(L)` + `S.save` order crash-safe.

## Phase 4 — kernels & eval gating

- Install `causal-conv1d` and `flash-linear-attention` for this venv (kills the two "falling back to its
  reference PyTorch implementation ... much slower" warnings on P1/P2). Then regenerate
  `ref_top64.pt` and re-run one P2 sense check; do not reuse pre-install ref logits.
- `--skip-eval` (or `--eval`) flag gating `q8_head` + `final_eval` in `cmd_gptq` and `cmd_polish` for
  tuning runs.

---

## Phase 5 — End-to-end results (Phase 0 -> Phase 4)

Full table, parity notes and Phase 4 kernel caveats: `~/bcq/perf/phase5/summary.md`.

- Commits: Phase 1 `ca1f39f`, Phase 2 `cd8116b`, Phase 3 `113c37c`, Phase 4 `9df065f`.
- P4 layer: 60-61 s (Phase 0) -> 42 s (Phase 2) -> 39-41 s (Phase 3); peak 5.81 GiB unchanged.
  `Memcpy DtoH` in chunk-0 window: 2.138 s -> 50.3 ms; copies group 4911 ms -> 727 ms.
- P5 layer: 61 s (Phase 0) -> 30 s (Phase 1) -> 25 s (Phase 3); peak 4.63 -> 4.57 GiB.
- Final reference-kernel parity check (`BCQ_REF_KERNELS=1`, `--layers 0:1 --skip-eval`):
  P4 layer00 bit-identical vs `p4_baseline_layer00.pt` (200/200 tensors, 42 s);
  P5 layer00 allclose vs `phase1base` (max diff 1.5e-5, val 0.00144 -> 0.00136 KEEP, 27 s).
- Phase 4 installed `flash-linear-attention 0.6.1` + custom sm_86 `causal-conv1d 1.7.0`; default fast
  kernels remove fallback warnings but change GPTQ outputs via reduction order and pay first-run Triton
  JIT compile; `BCQ_REF_KERNELS=1` pins reference kernels for bit-exact parity. `--skip-eval` skips
  `q8_head` + `final_eval` on tuning runs; default final evaluation behavior unchanged.

## Phase 6 — Dynamic VRAM-aware caching (2026-12-16)

Summary: `~/bcq/perf/phase6/summary.md`. `vram_ok()` checks `torch.cuda.mem_get_info()` against
`cache + active chunk + BCQ_VRAM_MARGIN_GIB` (default 1.25 GiB); both P4 `mlp_cache` and P5
train/val prefix slices use GPU resident tensors when safe, else pinned host + `non_blocking=True`.
Multi-epoch P5 reuses the same prefix cache. Swaps-free stream checkpoint snapshots prevent async
save races.
- P4 `--layers 0:1 --skip-eval`, `BCQ_REF_KERNELS=1`: bit-identical vs Phase 0 baseline
  (200/200 tensors) in CUDA-cache and pinned fallback; peak 6.93 GiB profiled (1.11 GiB mlp cache),
   41-42 s layer.
- P5 same flags: allclose vs Phase 1 baseline (max diff 3.05e-5 CUDA / 1.53e-5 pinned), val
  `0.00144 -> 0.00136 KEEP`; peak 4.57 GiB, 25-27 s layer.

## Hardware requirements (measured Phase 0–6)

Single-layer execution on `perf/quant-speedup`, Qwen4-35B-A3B:

| resource | hard floor (tight / pinned fallback) | recommended (full GPU cache + overlap) | what breaks below floor |
|---|---|---|---|
| GPU VRAM | 8 GB (headless / light desktop), `BCQ_VRAM_MARGIN_GIB` ~1.0–1.5 | 10–12 GB+ (RTX 3080 10 GB used) | P4 peaks 5.81 GiB (`mlp_cache=pinned`) / 6.93 GiB (`mlp_cache=cuda`, 1.11 GiB); P5 4.57–4.63 GiB (`prefix_cache=cuda` 0.50 GiB); < 8 GB risks CUDA OOM without changing `--hchunk`/`--bs` |
| System RAM | 24 GB (+ NVMe swap/zram) | 32 GB+ | startup RSS ~5.8 GB + residual streams (`S.h`) + CPU `Wall`/prefetch (~2–3 GB) + one async save + pinned buffers (~1.1–1.6 GB locked) cause `systemd-oomd` / swap thrash on 16 GB |

A 6 GB card is edge-only: P5 fits (~4.6 GiB), P4 (~5.81 GiB before
display/CUDA context) likely OOMs unless `--hchunk`/`--bs` are changed (which
changes GPTQ results). On an 8 GB card, `vram_ok()` keeps P4 in pinned mode
(~5.81 GiB peak) instead of pushing past 8 GB.
