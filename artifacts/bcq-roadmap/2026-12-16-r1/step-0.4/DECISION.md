# Step 0.4 — Decision

- STATUS: APPROVED
- Rationale: BC-250 PreonStar full 40-layer validation completed for baseline `v4a-cal4a-u8`: resident GPU weights 11.97 GiB `< 12.0 GiB`, UMA min available 1,818.64 MiB during 2K/4K bench (no OOM, no NaN/Inf, clean exits), model load 19.18–19.36 s, prefill 1,269.31 / 1,227.83 / 1,121.54 t/s and decode 96.47 / 97.04 / 66.69 t/s at ctx 2048/4096/32768. Full-budget `p36-eval hard-smoke` (1024 tokens) is 7/12 passed / 3 failed / 2 incomplete (budget-limited); Step 0.2 pass@1 suite reproduces QA 1.0 and generation pass@1 1.0 with zero harness errors. All telemetry/eval artifacts and ledger record written. The only failure was an intentional memory-sampler probe while an older bench process was resident; cleaned and rerun successfully.
- Next Step: step-0.5
