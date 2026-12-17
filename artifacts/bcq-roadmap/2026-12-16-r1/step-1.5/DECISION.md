# Step 1.5 — RCO-Inspired `down_proj` vs. `gate_up` Bit Asymmetry Audit (Fast-Fail) — DECISION

## STATUS: REJECTED (early exit, no-op)

- Rationale: the pre-screen (`rco_asymmetry_audit.json`) shows `alloc_v4a_cal4a_u8` already allocates MORE bits to `down_proj` than to `gate_up`: 2.8114 vs 2.6696 bpw (+0.1418) over all layers, down heavier on 36/40 layers, and still +0.0542 on deep layers (16/20). The RCO reference files do not support the hypothesis either: Q3_K gives `down` FEWER bits than `gate_up` (-0.2094 deep mean, 2/20 layers down > gate_up), Q3_K_XXS is weakly positive and Q2_K_XL is the only clearly down-heavy file. There is no systematic under-allocation of `down_proj` to correct, so the fast-fail gate ends the step with zero GPU runs.
- No candidate qdir/ck was created, so nothing to prune. Rollback: not applicable; baseline `v4a-cal4a-u8` (assistant KL 0.061921) unchanged.
- Next: Step 2.2 was NOT started. If the RCO idea is revisited, it should target codebook/scale recovery (GSQ-style, the Step 2.2 addendum) rather than a raw bit reallocation between projections.
