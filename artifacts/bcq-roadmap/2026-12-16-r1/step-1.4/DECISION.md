# Step 1.4 — GEMQ Router Tuning vs. RoCo RMSNorm-Only — DECISION

## STATUS: REJECTED

- Rationale: both arms improved held-out routing overlap on the calibration corpus (A: 13/40 layers, mean +0.00122 kept; B: 6/40, mean +0.00213 kept) but neither moved eval6 beyond noise: A assistant KL 0.0629 vs baseline 0.0619 (paired -0.0010, 95% CI [-0.0025, +0.0007]), B 0.0633 (paired -0.0013, CI [-0.0028, +0.0001]). Both CIs include 0 and |delta| < 0.005 gate, and cumulative router drift is unchanged (+0.00015 / -0.00027 mean wov). This matches the REJECT gate "no eval6 improvement beyond the gate". Prose PPL also did not improve (6.778 / 6.776 vs 6.762 baseline).
- Root cause: local router error is already ~1% (local wov 0.990); the residual gap comes from accumulated hidden-state drift, which router-only or RMSNorm-only tuning cannot recover (same conclusion as the 2026-12-09 oracle-router result).
- Rollback: baseline `v4a-cal4a-u8` remains best (assistant KL 0.061921, pass@1 1.0/1.0).
- Pruned: `q_alloc_v4a_cal4a_u8-step11b_step14gemq`, `ck_step14gemq_alloc_v4a_cal4a_u8-step11b`, `q_alloc_v4a_cal4a_u8-step11b_step14roco` (failed first RoCo run), `q_alloc_v4a_cal4a_u8-step11b_step14roco2`, `q_alloc_v4a_cal4a_u8-step11b_step14gemq_smoke`, `q_alloc_v4a_cal4a_u8-step11b_step14roco_smoke`.
