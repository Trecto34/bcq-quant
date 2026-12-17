# Step 0.3 — Decision

- STATUS: REJECTED
- Rationale: Across `repeat_penalty` 1.2/1.3/1.4, none met the APPROVE gate. Baseline `1.0` loop_rate was 0.0 under the corrected within-segment metric, so every candidate's loop reduction was 0.0 with 95% CI [0,0] (not significant, <0.10 required). `1.2` and `1.3` dropped coding pass@1 from 8/8 to 7/8 (-0.125), exceeding the <=0.05 coding-drop gate; `1.3` also dropped reasoning QA to 6/8 (degenerate thinking on `reason_01`, wrong answer on `reason_03`, illegal dunder in `code_06`). `1.4` significantly regressed overall pass@1 (-0.5625, 95% CI [-0.8125,-0.3125]) and caused 4/16 length truncations despite zero harness errors. No penalty reduced loops/degeneration without quality loss; throughput ratio stayed 0.94-0.96x.
- Rollback: keep `repeat_penalty=1.0` (server default/off) for the next step; no model/VRAM changes were made. Failures and raw responses retained for audit in `raw_rep_penalty.json`.
- Next Step: step-0.4
