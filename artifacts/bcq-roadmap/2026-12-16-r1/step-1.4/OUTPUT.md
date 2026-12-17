# Step 1.4 — GEMQ Router Tuning vs. RoCo RMSNorm-Only — OUTPUT

## Numbers (from `ab_step1_4_eval.json`, the eval6 dumps/reports, `drift_*.json` and the arm logs in this folder)
Baseline `v4a-cal4a-u8` (qdir `q_alloc_v4a_cal4a_u8-step11b`): assistant KL **0.061921** (CI [0.057055, 0.067049]), all-6 KL **0.2996**, WikiText-2/prose PPL **6.761856**.

| Arm | Layers kept | Mean held-out ov delta (kept / all) | eval6 assistant KL | Paired A-B | 95% CI | Verdict | all-6 KL | prose PPL | Drift mean wov (asst) |
|---|---|---|---|---|---|---|---|---|---|
| A: GEMQ router refit | **13/40** (0-6,8,9,11,12,14,18) | +0.00122 / +0.00047 | 0.0629 | -0.0010 | [-0.0025, +0.0007] | **noise** | 0.2993 | 6.778 | 0.8588 (0.8866) |
| B: RoCo RMSNorm-only | **6/40** (0,9,21,25,29,33) | +0.00213 / +0.00033 | 0.0633 | -0.0013 | [-0.0028, +0.0001] | **noise** | 0.2983 | 6.776 | 0.8584 (0.8861) |

- Arm A runtime 682 s, peak 5.70 GiB, max `|dW|/|W0|` 0.0224 (cap 0.06). Arm B runtime 627 s, peak 6.53 GiB.
- Router drift (`bench/router_drift.py --chunk-step 4`, 30 chunks): baseline mean wov 0.85863 (asst 0.88603), arm A 0.85878 (asst 0.88663) -> **+0.00015 / +0.0006**, arm B 0.85836 (asst 0.88606) -> **-0.00027 / +0.00004**. Local (router-only on teacher MoE input) wov: baseline 0.99033, A 0.98775, B 0.99033. Both arms leave cumulative routing drift essentially unchanged (deltas ~1e-4, i.e. far below the 0.005-scale effects the fit targets).
- pass@1: **not run / disqualified** for both arms (no eval6 improvement); baseline pass@1 stays QA/gen 1.0/1.0 from Step 0.2.

## Artifacts
- `ab_step1_4_eval.json`, `armA_gemq_eval6.kl` + `armA_eval6.report.md` + `armA_ci.json`, `armB_roco_eval6.kl` + `armB_eval6.report.md` + `armB_ci.json`
- `drift_base.json`, `drift_armA.json`, `drift_armB.json` (+ logs)
- `gemq_full2.log`, `roco_full2.log`; overlays `~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b_step14gemq/routers.pt`, `..._step14roco2/norms.pt`
- Code: `tests/step14/roco_norm.py`, `--norms` overlay in `code/bcq_eval6.py`, `--router/--norms` overlays in `bench/router_drift.py`

## Notes / limits
- The router corpus (`route_rows.pt`, 64 rows, sha1 `7e169f3ded44`) is disjoint from eval6 (max shared run 93 tokens, 2.5% boilerplate shingles), so the held-out overlap gains are honest but tiny in absolute terms (+0.001-0.002).
- Both arms optimize routing agreement; drift shows the remaining error is hidden-state drift, not router or norm error (local wov is 0.99 already). Norm-only tuning cannot fix that.
- The full GEMQ run was restarted after the 22:10 PC reboot (first attempt lost after layer 0).
