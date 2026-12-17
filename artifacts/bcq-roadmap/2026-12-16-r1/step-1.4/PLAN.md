# Step 1.4 — A/B Test GEMQ Router Tuning vs. ProQuant RoCo (RMSNorm-Only)

## PLAN
- Baseline Commit / Artifact: repo commit `9ee6e3cc61b247b4347acfa015a61425ff71aa76`; baseline `v4a-cal4a-u8`, qdir `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b` (P4 output), frozen eval6 dump `~/bcq/eval6/v4a_cal4a_u8alloc.kl`.
  - Baseline reference: eval6 assistant KL `0.061921` (CI `[0.057055, 0.067049]`), all-6 KL `0.2996`, WikiText-2 prose PPL `6.761856`, pass@1 QA `1.0` / generation `1.0` (Step 0.2).
  - Stage 1.1 Qronos, 1.2 ThinQuant and 1.3 CASA+MIXQUANT were all REJECTED, so the best Stage 1 candidate is the unchanged baseline.
- Target Footprint & Hardware Constraints: RTX 3080 10 GB VRAM (`<10 GiB`), resident BCQ `<12.0 GiB` (baseline 11.978 GiB); disk guard `>=15 GiB` and `>=10%` free before heavy steps. No new model format: both arms only change router weights (Arm A) or 1-D RMSNorm weights (Arm B), so packed size is unchanged.
- Router corpus (shared by both arms, disjoint from eval6, held-out tail last):
  `~/bcq/.venv/bin/python bench/make_routerset.py --out ~/bcq/work-cal4a/route_rows.pt --rows 128 --len 2048 --tokens ~/bcq/eval6/eval6.tokens.bin --model-dir ~/bcq/src/tokenizer-compat`
  Sources are disjoint from eval6 (later rows / disjoint splits / disjoint datasets), rows sharing a >=128-token run with eval6 are dropped, and `val-frac=0.125` rows are written last as validation.
- Arm A (GEMQ-style router tuning): existing 1E `route` path, router only:
  `~/bcq/.venv/bin/python -u code/bcq_quant.py --src ~/bcq/src --work ~/bcq/work-cal4a route --qdir alloc_v4a_cal4a_u8-step11b --corpus ~/bcq/work-cal4a/route_rows.pt --tag step14gemq --bs 2 --rank 16 --dw-max 0.06 --steps 400 --fit-tokens 262144 --ov-margin 0.0005`
  - Loss: KL(teacher top-8 routing || student) + L2 anchor to the BF16 router; hard `||dW||/||W0|| <= 0.06`; per-layer KEEP only if held-out weighted top-8 overlap beats the P4 q8r router by `0.0005`, else ROLLBACK. Overlay `routers.pt`.
- Arm B (ProQuant RoCo, RMSNorm-only): new `tests/step14/roco_norm.py`, same corpus and train/val split.
  - Freeze all router/expert/trunk weights; train ONLY 1-D RMSNorm weights (`linear_attn.norm.weight`, `*_hyper_connection.hc_norm.weight`) with Adam, loss = KL(teacher top-8 routing || student) + `0.1 *` relative output MSE vs the BF16 teacher + `1e-3 *` ||w - w0||^2 / ||w0||^2, per-layer KEEP only if held-out weighted top-8 overlap improves, else ROLLBACK. Overlay `norms.pt`.
- Evaluation (both arms, same harness):
  - `bcq_eval6.py` full 120 chunks with the overlay (`--router` / new `--norms`) vs frozen baseline dump; `tests/eval6/ci.py --min-delta 0.005` paired bootstrap gate.
  - `bench/router_drift.py` on eval6 (`--chunk-step 4`) for baseline and each arm: mean top-8 Jaccard, weighted overlap, local (router-only) drift.
  - Held-out PPL: eval6 prose (WikiText-2) PPL from the eval6 summary; plus held-out route-corpus routing metrics from each arm's own validation tail.
  - `pass@1`: BC-250 suite only for an arm that passes eval6; disqualified arms are recorded, not run.
- APPROVE Gate:
  - Winner improves held-out routing stability AND eval6 assistant KL beyond the Step 0.1 gate (`|Δ| >= 0.005`, paired 95% CI excludes 0, correct direction) on in-distribution eval, with held-out PPL and `pass@1` not regressing outside their CIs.
- REJECT Gate:
  - Improves calibration/routing metrics only while held-out PPL or `pass@1` regresses (DRQ failure mode), or no eval6 improvement beyond the gate. Record rollback to baseline.
