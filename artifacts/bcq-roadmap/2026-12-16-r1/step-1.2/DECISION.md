# Step 1.2 — Decision

- STATUS: REJECTED
- Rationale: ThinQuant thin-subspace rotation prototype ran well within bounds (7.54 s total, peak 4.568 GiB VRAM, rotation state 0.036 GiB, finite), and reduced the centered activation-outlier ℓ4 objective by 28.1% vs fixed WHT-32. However held-out activation-weighted quantization error improved only 1.79% relative (0.092273 -> 0.090624) on 16 experts, below the pre-registered 5% clean-improvement gate, with per-expert regressions. Per approval criteria (no clean target-error/KL improvement) the candidate is rejected early and was not promoted to full 40-layer GPTQ/eval6/pass@1 on BC-250. Baseline remains `v4a-cal4a-u8` with fixed random-sign WHT-32; Step 1.1 remains rejected.
- Next Step: step-1.3
