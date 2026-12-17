# Step 1.3 — Decision

- STATUS: REJECTED
- Rationale: CASA diagonal-Kronecker sensitivity + MIXQUANT tail safeguards met the footprint gates (resident 11.978 GiB <12.0 GiB; safeguards feasible: min layer bpw 2.417 -> 2.501, max lowest-codec frac 0.682 -> 0.600, min high-codec/layer 4 -> 12) and lowered the allocator's predicted objective (0.19469 -> 0.18206). However full 40-layer GPTQ + full eval6 degraded assistant KL from 0.061921 to 0.066794 (paired A-B -0.0049, 95% CI [-0.0065,-0.0032]; wrong direction and below the >=0.005 improvement gate); all-6 KL 0.3049 vs 0.2996 and WikiText-2 PPL 6.7656 vs 6.7619. No quality improvement; candidate disqualified before BC-250 pass@1 and pruned. Rollback to baseline `alloc_v4a_cal4a_u8` / scalar P3; retain allocator flags for future experiments.
- Next Step: step-1.4
