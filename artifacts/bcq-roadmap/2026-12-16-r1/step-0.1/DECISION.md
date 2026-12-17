# Step 0.1 — Decision

- STATUS: APPROVED
- Rationale: Deterministic fixed-seed (0) 4,000-resample paired/chunk bootstrap CI harness added in `tests/eval6/ci.py`; baseline `v4a-cal4a-u8` reproduces documented assistant KL `0.0619` (exact 0.061921) with 95% CI [0.057055, 0.067049] (width 0.009994). Non-chat KLD 0.116116 CI width 0.049488 and WikiText-2 PPL 6.761856 CI width 2.093581 quantified; paired CI smoke check reproduces significant -0.0052 delta with CI half-width 0.0018, supporting the new >=0.005 KL gate. Re-run is byte-identical. No GPU was available for a fresh model forward; frozen baseline raw dump hash was verified and re-scored. Disk headroom stayed at 70.04 GiB free with 32 KiB of artifacts.
- Next Step: step-0.2
