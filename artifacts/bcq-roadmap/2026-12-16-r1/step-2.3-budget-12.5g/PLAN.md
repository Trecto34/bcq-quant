# Step 2.3-budget-12.5g — Build and Gate a 12.50 GiB BCQ v3.0 Candidate (clean rerun, `step23r`)

## History (attempts before this rerun, all discarded)
- dsh attempts `step23`, `step23b`, `step23c`, `step23fix` (2026-12-17 10:13-11:05) are void:
  - `step23` hit CUDA OOM at layer 11; the resume started at layer **12** because of a late-binding lambda in the
    background checkpoint save (`code/bcq_quant.py:1188`, same pattern at `:1498`), so layer 11 was skipped and
    layers 12-39 got wrong input streams. Its KLD 0.2478 is invalid; `step23fix` (layer 11 alone) gave KLD 10.78.
  - `step23b` OOM at layer 10 -> non-PD H assert; `step23c` was stopped by dsh (SIGTERM) at layer 18.
  - Their allocation `alloc_v4b_step23_12p5g` is **12.500009 GiB** exactly (9,496 B over 12.50 GiB): the bpw-based
    estimate did not count the 40 expert tables (40 x 8 KiB).
  - All their qdirs/ck dirs and the 8 GB `candidate_eval6.kl.ck` were pruned (64 GB). Old logs kept as evidence.

## Fixes before this run
- `code/bcq_quant.py:1188,1498`: `lambda L=L, snap=stream_snap: S.save(L + 1, snap)` (bind at queue time).
  Checked: with a busy writer and the loop variable moved on, the old lambda writes `next=12`, the fix `next=11`.
- `code/bcq_codecs.py` `gptq`: assert H is finite before `cholesky_ex`. A CUDA OOM in cholesky raises
  `OutOfMemoryError` (it does not return `info != 0`); damping escalation only follows a non-PD matrix and always
  prints `gptq: escalated damping ...`. The run log is checked for that line (must be absent).
- `.gitignore`: `*.ck/`.

## Baseline (locked)
- `v4a-cal4a-u8`: qdir `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b`, frozen dump `~/bcq/eval6/v4a_cal4a_u8alloc.kl`,
  assistant KL **0.061921** (CI [0.057055, 0.067049]), all-6 0.2996, prose (WikiText-2) PPL **6.761856**.
- GPTQ flags of the baseline: `gptq --alloc alloc_v4a_cal4a_u8 --bs 2 --scales u8 --cb gauss` (hchunk 32).

## P1/P2 provenance (honest)
- P1 stats `~/bcq/work-cal4a/stats/layer00..39.pt` are **not** the 10 Dec originals: the stats dir was absent and
  Step 1.3 recollected them on **2026-12-16 20:31-20:38** (`stats --bs 4`, cal4a `corpus.pt` of 10 Dec).
  Step 1.3's scalar re-allocation from them gave `{pv2 6623, pv25 5411, pv3 6995, nf4b 1451}` vs the baseline's
  `{6620, 5409, 7001, 1450}` -> near-identical, but the baseline alloc and this alloc use different stats files.
- P2 `sense.json` is the 10 Dec original (unchanged). No P1/P2 recomputation in this step.

## Exact budget (packed bytes, `tests/step23/exact_resident.py`)
- Byte counter = `bcq_pack.pack_matrix_xcoal` on zero arrays per (codec, proj, scale mode) + per-layer expert table
  U32[256,8]; 64 B blob alignment included. Self-check: reproduces the real container `~/bcq/v4a_cal4a_bcq.json`
  experts bytes **10,751,115,264** exactly (fp16 layout of that pack).
- Baseline u8 alloc: experts 10,751,115,264 B; + trunk 1,594,084,632 + bucketed `hb995ml995` head 337,664,000
  (72,700 hot q8r rows 151,216,000 + 175,620 cold nf4b rows 185,454,720 + perm 993,280) = 12,682,863,896 B = 11.8118 GiB.
  Full q8r head = 516,505,600 B -> bucket saves 178,841,600 B (170.56 MiB).
- Target **12.435 GiB** (66.6 MiB headroom under 12.50 GiB): experts budget -> `--bpw 2.836164`.
- `alloc --bpw 2.836164 --name alloc_v4b_step23r_12p43g --ladder pv2,pv25,pv3,nf4b --scales u8 --lam 0.60 --alpha 0.70`
  -> counts `{pv2 4930, pv25 4293, pv3 8709, nf4b 2548}` (vs baseline -1690 / -1116 / +1708 / +1098), 2.8361 bpw,
  pred_obj 0.15361 (baseline 0.19480); exact experts 11,420,172,288 B -> **total 13,351,920,920 B = 12.434945 GiB**.

## Commands
- GPTQ: `BCQ_VRAM_MARGIN_GIB=2.0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u code/bcq_quant.py --src ~/bcq/src --work ~/bcq/work-cal4a gptq --alloc alloc_v4b_step23r_12p43g --tag step23r --bs 2 --scales u8 --cb gauss`
  (hchunk stays 32: the cold-expert prior is a mean over one chunk, so `--hchunk 16` would change numerics;
  used only if the 32 run fails on memory). VRAM sampled every 2 s to `vram_gptq_step23r.csv`.
- eval6: `code/bcq_eval6.py --tokens ~/bcq/eval6/eval6.tokens.bin --ref ~/bcq/eval6/eval6.ref.bin --out <step>/candidate_eval6.kl --qdir ~/bcq/work-cal4a/q_alloc_v4b_step23r_12p43g-step23r --ck ~/bcq/eval6/step23r.kl.ck`
- CI: `tests/eval6/ci.py ~/bcq/eval6/eval6.meta.pc.json ~/bcq/eval6/eval6.tokens.bin ~/bcq/eval6/v4a_cal4a_u8alloc.kl <step>/candidate_eval6.kl --min-delta 0.005`
- Report: `~/bcq/eval6/report.py ~/bcq/eval6/eval6.meta.pc.json ~/bcq/eval6/eval6.ref.bin <step>/candidate_eval6.kl`
- If eval6 passes: `bcq_pack.py --expert-scales u8`, then `bcq_pack_head_bucket.py --hot-mass 0.995 --extra-hot <ml>`, exact resident breakdown.

## Gates
- Run validity: 40/40 layer files, zero `escalated damping` lines, zero OOM, VRAM peak (nvidia-smi, all processes) < 9.5 GiB.
- APPROVE: assistant KL improves >= 0.005 over 0.061921 with paired 95% CI excluding 0, prose PPL not worse than
  6.761856 beyond noise, packed resident <= 12.50 GiB.
- REJECT: CI includes 0 or |delta| < 0.005, prose regression, resident > 12.50 GiB -> prune candidate qdir/ck.

## STATUS: APPROVED (see DECISION.md)
