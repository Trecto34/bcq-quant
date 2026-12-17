# Step 2.4 — Lever 1: cal4a + cal21 calibration at the BCQ-M size — REJECTED (2026-12-17)

**Change:** P1 stats and P4 GPTQ on 107 calibration rows = the 71 cal4a rows + 36 cal21 train rows
(`tests/lever1/make_mix.py`, proportional by domain/language: code 9, chat-en 7, chat-pt 5, general-pt 4, math 4, tools 4,
agentic 3; the cal21 val tail is never used). Eval rows, domain taxonomy and `ref_top64.pt` unchanged.
Everything else is step23r: alloc `--bpw 2.836164 --ladder pv2,pv25,pv3,nf4b --scales u8 --lam 0.60 --alpha 0.70`,
exact resident 13,351,920,920 B (= the step23r limit), GPTQ `--bs 2 --scales u8 --cb gauss`, `BCQ_VRAM_MARGIN_GIB=2.0`.
Pipeline: `tests/lever1/run_lever1.sh` (13:12–14:07, sequential, RAM watchdog).

**Run health:** 40/40 layers, 0 OOM, 0 escalated damping, 0 resume; VRAM peak 9,268 MiB (whole GPU);
min MemAvailable 3,572 MiB (GPTQ RSS 17.2 GB + 2.6 GB swap: the 51% bigger corpus grows the streams and the pinned
mlp cache 1.11 -> 1.68 GiB).

| eval6 (torch, 120 chunks) | step23r (BCQ-M) | lever 1 | paired A-B, 95% CI |
|---|---:|---:|---|
| assistant KL (gate) | 0.0531 | 0.0537 | -0.0006 [-0.0023, +0.0012] **noise** |
| all-6 KL | 0.2752 | 0.2713 | +0.0040 [-0.0014, +0.0096] noise |
| WikiText-2 PPL (prose) | 6.702 | 6.681 | — |
| assistant top-1 / top-5 | 93.67% / 99.80% | 93.59% / 99.81% | — |
| P4 corpus KLD / top-1 | 0.1387 / 0.880 | 0.1439 / 0.879 | — |

Domain KL (all tokens): tools 0.6656 -> 0.6391, chat 0.1163 -> 0.1120, code 0.1076 -> 0.1107, agentic 0.3889 -> 0.3901,
math 0.2107 -> 0.2120, prose 0.1624 -> 0.1637. Against v3.0 (0.0619) it is still +0.0082 [+0.0062, +0.0105].

**Decision: REJECTED.** The gate needs a paired 95% CI that excludes 0 in the right direction; both CIs include 0.
The extra cal21 rows move quality between domains (tools/chat up, code/math/prose down a little), with no net gain.
Kept: step23r stays BCQ-M; no repack, no BC-250 change.
Pruned: `q_alloc_v4b_l1_12p43g-l1` (20 GB), `ck_gptq_*` and `ck_stats` (15.4 GB). Kept `~/bcq/work-cal4a21` (128 MB:
corpus, stats, alloc) and here `candidate_eval6.kl`, reports, CI files, logs.
