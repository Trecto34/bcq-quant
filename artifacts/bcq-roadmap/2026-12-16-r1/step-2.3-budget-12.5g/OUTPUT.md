# Step 2.3-budget-12.5g — OUTPUT (clean rerun `step23r`, driven by Claude Code)

## Result: APPROVED on eval6 + resident size; BC-250 pass@1 pending

## Fixes made before the run
- `code/bcq_quant.py:1188,1498`: checkpoint lambda binds `L`/snapshot at queue time (old code resumed at L+2 and
  skipped a layer; reproduced: old `next=12`, fixed `next=11`).
- `code/bcq_codecs.py` `gptq`: assert finite H before `cholesky_ex`. A CUDA OOM raises `OutOfMemoryError`; damping
  escalation only follows a non-PD matrix and always prints `gptq: escalated damping`. This run: **0** such lines.
- `.gitignore`: `*.ck/`. `tests/step23/exact_resident.py`: exact packed-byte counter (uses `bcq_pack.pack_matrix_xcoal`).
- Pruned the void dsh attempts (64 GB). Old dsh budget file kept as `budget_12p5g.dsh-void.json`
  (its alloc was 12.500009 GiB: 9,496 B over the limit).

## Allocation (`alloc_v4b_step23r_12p43g`, `--bpw 2.836164 --scales u8 --lam 0.60 --alpha 0.70`)
| codec | baseline | candidate | diff |
|---|---|---|---|
| pv2 | 6620 | 4930 | -1690 |
| pv25 | 5409 | 4293 | -1116 |
| pv3 | 7001 | 8709 | +1708 |
| nf4b | 1450 | 2548 | +1098 |
- experts 2.8361 bpw (baseline 2.6700); gu 2.787, dn 2.935; pred_obj 0.15361 (baseline 0.19480).
- P1 stats: Step 1.3 recollect of 2026-12-16 (not the 10 Dec files); P2 sense.json of 10 Dec.

## GPTQ (40 layers, sequential, `BCQ_VRAM_MARGIN_GIB=2.0`, hchunk 32, `--bs 2 --scales u8 --cb gauss`)
- 11:11-11:35 (24 min), 40/40 layer files, 0 OOM, 0 damping escalations, 0 resumes; mlp cache pinned on every layer.
- nvidia-smi peak **9,281 MiB** (whole GPU, incl. ~0.9 GiB Helium/WebKit) < 9.5 GiB.
- Corpus proxy KLD **0.1387** (baseline 0.1545), top-1 0.880.

## eval6 (vs frozen `~/bcq/eval6/v4a_cal4a_u8alloc.kl`)
- Assistant KL **0.0531** vs **0.0619**: paired A-B **+0.0088**, 95% CI **[+0.0069, +0.0107]**, significant (79 chunks, gate 0.005).
- All-6 KL **0.2752** (0.2996); prose (WikiText-2) PPL **6.702** (6.762); assistant top-1 93.67%.
- Domain KL, candidate (baseline): tools 0.6656 (0.7090), agentic_code 0.3889 (0.4072), code 0.1076 (0.1225), math 0.2107 (0.2223), chat 0.1163 (0.1378), prose 0.1624 (0.1988).
- nvidia-smi peak during eval6: **9,823 MiB** (whole GPU, at 11:38 during the first layers) — above 9.5 GiB, no failure.

## Pack and exact resident size
- `code/bcq_pack.py --expert-scales u8 --pack-ple skip` -> `~/bcq/packed_step23r/v4b-step23r-u8` (experts 11,420,172,288 B,
  equal to the byte-counter prediction; `--check-container` match `u8`).
- Head bucket (`bcq_pack_head_bucket.py --hot-mass 0.995 --extra-hot`) -> `~/bcq/packed_step23r/v4b-step23r-u8-hb995ml995r`:
  65,660 hot q8r rows + 182,660 cold nf4b (cold rel_err 0.0927), verify: perm ok, hot rows bit-identical.

| part | bytes | MiB |
|---|---|---|
| trunk | 1,594,084,632 | 1520.24 |
| experts (u8 scales) | 11,420,172,288 | 10891.12 |
| lm_head hot (q8r) | 136,572,800 | 130.25 |
| lm_head cold (nf4b) | 192,888,960 | 183.95 |
| lm_head perm | 993,280 | 0.95 |
| **total** | **13,344,711,960** | **12726.51 (12.4282 GiB)** |
- Headroom to 12.50 GiB: **73.5 MiB**. With the shipped 12-10 hot set (72,700 rows) the total is 13,351,920,920 B = 12.4349 GiB.

## Update 12:03 — exact shipped v3.0 head
- Hot IDs = `perm[:72700]` of `Trecto/Qwen4-35B-A3B-BCQ` main `head.safetensors` (HTTP range read of header + perm only, 993,280 B).
- Rebuilt with the 12-10 clip set (`--clips 1.0,0.95,0.9,0.85,0.8,0.75,0.7`, q36 `4882b3d` default; the current default
  of 23 clips gives rel_err 0.092666 and different cold bytes) -> `~/bcq/packed_step23r/v4b-step23r-u8-hb995ml995`.
- `cold_rel_err` **0.093095** (= shipped); SHA-256 of `lm_head` (151,216,000 B), `lm_head_cold` (185,454,720 B) and
  `lm_head_perm` (993,280 B) **identical** to the shipped v3.0 head; `head_bucket` block identical; `lm_head_cold.weight`
  meta identical except the extra `"signs_key": null` the newer packer writes.
- Final resident: 1,594,084,632 + 11,420,172,288 + 337,664,000 = **13,351,920,920 B = 12.434945 GiB** (66.6 MiB headroom).
  The 12-10 7-language KL check (0.0021) applies unchanged, because the head bytes are the same.
- The 65,660-row `hb995ml995r` pack was deleted (superseded).

## Limits / honest notes
- The 12-10 `hb995ml995` inputs (`lm_head_mass.npy`, `ml/cal.extra0.995.npy`) no longer exist on PC or BC-250.
  Rebuilt in `~/bcq/eval6/hb995ml995_rebuild/` from `eval6.ref.bin` (99.5% -> 29,646 rows; the 12-10 note says 28,456)
  + `cal.unbound.ref.bin` extra (36,014 rows; 12-10 had 44,244). Union 65,660 != 72,700, so this head is **hb995ml995r**,
  not the shipped set. eval6 does not see cold rows; a multilingual KL check of this head was not run.
- BC-250 load / pass@1 / tok/s: **not run** (pending). The pack needs a `ple_ngram.bin` symlink before install.
- Corpus and eval6 GPTQ flags match the baseline; `expandable_segments:True` only changes allocation.

## Artifacts
`PLAN.md`, `OUTPUT.md`, `DECISION.md`, `ab_step2_3_eval.json`, `resident_step23r.json`, `candidate_eval6.kl`,
`candidate_eval6.report.md`, `candidate_ci.txt`, `gptq_step23r.log`, `candidate_eval6_step23r.log`, `pack_step23r.log`,
`head_bucket_step23r.log`, `vram_*_step23r.csv`; void dsh logs `gptq_step23{,b,c}.log`, `candidate_eval6.log`.
Kept: qdir `~/bcq/work-cal4a/q_alloc_v4b_step23r_12p43g-step23r` (20 GB), packs `~/bcq/packed_step23r/` (15 GB).
Pruned: GPTQ ck (5.5 GB). Guard OK, 859 GiB free.
