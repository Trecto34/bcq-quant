# Step 2.3-budget-12.5g — DECISION

## STATUS: APPROVED (eval6 + resident size); BC-250 pass@1 pending

- Rationale: the clean rerun `step23r` (alloc `alloc_v4b_step23r_12p43g`, +638 MiB (669,057,024 B) of routed-expert bytes:
  pv2/pv25 -> pv3/nf4b, u8 scales, zero shader change) improves eval6 assistant KL from 0.061921 to 0.0531
  (paired +0.0088, 95% CI [+0.0069, +0.0107], excludes 0, above the 0.005 gate). Prose PPL improves 6.762 -> 6.702,
  all-6 KL 0.2996 -> 0.2752, and every domain KL improves. The run was valid: 40/40 layers, 0 OOM, 0 damping
  escalations, 0 resumes, GPTQ VRAM peak 9,281 MiB.
- Resident: exact packed size 13,344,711,960 B = **12.4282 GiB** (73.5 MiB under 12.50 GiB) with the rebuilt
  99.5% head bucket; 12.4349 GiB with the shipped 72,700-row hot set. Both <= 12.50 GiB.
- Conditions before shipping as v3.0 default:
  1. BC-250 headless load + pass@1 QA/gen (must stay 1.0/1.0) + 2K M=1/MTP tok/s — not run.
  2. (Resolved 12:03) The head is now byte-identical to the shipped v3.0 hb995ml995 head (72,700 hot rows,
     cold_rel_err 0.093095, SHA-256 match); final resident 12.434945 GiB.
- Kept: qdir `~/bcq/work-cal4a/q_alloc_v4b_step23r_12p43g-step23r`, packs `~/bcq/packed_step23r/{v4b-step23r-u8, v4b-step23r-u8-hb995ml995}`.
- Not committed, not pushed, not uploaded.
