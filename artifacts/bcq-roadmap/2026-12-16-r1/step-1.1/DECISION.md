# Step 1.1 — Decision

- STATUS: REJECTED
- Rationale: `qronos_retract` + GPTAQ flags are implemented and isolated; VRAM gate passes (peak 6.871 GiB allocated / 7.635 GiB reserved in layer probe, full-run nvidia-smi peak 9,326 MiB, `<10 GiB`), no OOM/NaN/Inf, self-checks pass. However full eval6 candidate assistant KL 0.062654 vs official baseline 0.061921 (paired Δ -0.000733, 95% CI [-0.0025,+0.0011]) is noise and below the `>=0.005` gate; all-6 KL also slightly worse 0.3010 vs 0.2996. No statistically supported improvement over baseline, so per rejection criteria the prototype is rejected and BC-250 packing/pass@1 was not run (early disqualification). Keep `--qronos-retract` disabled by default and rollback to baseline flags.
- Next Step: step-1.2 (baseline path)
