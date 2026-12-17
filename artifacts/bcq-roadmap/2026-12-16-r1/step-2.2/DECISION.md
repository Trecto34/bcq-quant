# Step 2.2 — Memory-Safe RFT + BARQ + GSQ-Style Joint Grid/Scale Recovery on `cal21.pt` — DECISION

## STATUS: REJECTED

- Rationale: the memory problem was solved (evict-then-load, no prefetch) and the full 40-layer recovery completed (38/40 layers kept, 0 NaN, peak 7.14 GiB torch / 9.63 GiB nvidia-smi, no OOM), but eval6 does not clear the gate: assistant KL 0.0628 vs baseline 0.061921, paired A-B -0.0008 with 95% CI [-0.0023, +0.0007] (includes 0, |Δ| < 0.005). All-6 KL 0.2979 and prose PPL 6.752 are within noise of the baseline. This is the REJECT criterion "no eval6 improvement beyond the gate"; DRQ-style held-out regression was not observed (held-out val improved on 38/40 layers), the method is simply too small to move eval6.
- pass@1 was not run (BC-250 only after eval6 clears the gate).
- Format: zero-shader BCQ v3.0 unchanged (same allocation/shapes/codecs; codes uint8, scales f16); resident size stays the baseline's 11.978 GiB.
- Pruned: `q_alloc_v4a_cal4a_u8-step11b_step22gsq4` (19G) and all diagnostic/smoke candidate dirs; guard re-verified after pruning.
- Next: Stage 3 was NOT started. If revisited, the recovery needs a larger effective step size (the mean held-out gain was only 0.59%) or joint re-assignment on more steps before it can move eval6 by 0.005.
