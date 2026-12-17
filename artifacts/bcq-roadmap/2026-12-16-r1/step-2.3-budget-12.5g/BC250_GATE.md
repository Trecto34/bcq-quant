# Step 2.3 follow-up — BC-250 deploy and A/B gate (2026-12-17)

Runtime: `~/q36-port` @ b329f43 (same binaries as the Step 0.2/0.4 baselines), `--vulkan`.
One p36 process at a time. Raw files: `bc250_gate/` (gate.sh, CSV, stderr, pass@1 JSON).

| | BCQ-S `qwen4-35b-bcq-s` | BCQ-M `qwen4-35b-bcq-m` |
|---|---|---|
| experts | v3.0 v4a-cal4a-u8 (2.67 bpw) | step23r (2.836 bpw) |
| head | same file (hardlink): hb995ml995, 72,700 hot rows | same |
| PLE | q8_0, `mapped (q8_0)` in all 28 logs | same |
| resident (manifest) | 11.811837 GiB | 12.434945 GiB |
| load log, GPU weights (no MTP / MTP) | 11.80 / 12.06 GiB | 12.43 / 12.68 GiB |
| **p36 eval6 assistant KL** (120 chunks, KV q8/q4) | 0.0631 | **0.0539** (paired +0.0092, 95% CI [+0.0076, +0.0110]) |
| p36 eval6 assistant top-1 / top-5 | 92.91% / 99.76% | 93.55% / 99.80% |
| p36 eval6 all-6 KL / top-1 | 0.3022 / 86.98% | 0.2775 / 87.73% (CI [+0.0203, +0.0290]) |
| p36 WikiText-2 PPL (BF16 6.543) | 6.783 | 6.696 |
| pass@1 QA / generation (code, tool) | 6/6 = 1.0 / 10/10 = 1.0 (5/5, 5/5) | 6/6 = 1.0 / 10/10 = 1.0 (5/5, 5/5) |
| loops / truncations | 0 / 0 | 0 / 0 |
| 2K decode M=1, 3 reps (median) | 100.46, 100.89, 100.85 (100.85) | 99.77, 100.07, 100.34 (100.07) |
| 2K decode MTP d5 m1.0, 3 reps (median) | 160.21, 161.39, 162.24 (161.39) | 125.36, 127.35, 127.16 (127.16) |
| MTP d5 at frontiers 2K/4K/6K/8K (mean) | 162.4 / 107.9 / 141.4 / 117.5 (132.3) | 127.0 / 138.9 / 119.7 / 142.5 (132.0) |
| 2K prefill M=1 (median) | 1253 t/s | 1138 t/s |
| 32K (alloc 65,536) prefill / decode, 2 reps | 1078, 1019 / 80.1, 87.5 | 1043, 1034 / 82.4, 76.8 |
| 131K filled (alloc 131,200) prefill / decode | 875.8 / 78.1 | 851.8 / 70.9 |
| min MemAvailable: 2K / 32K / 131K | 1,834 / 1,503 / 758 MiB | 1,222 / 874 / 218 MiB |
| major page faults, 131K run | 42,762 | 73,219 |

## Reading

- **The board confirms the PC quality gain.** p36 eval6 through the real packs: assistant KL 0.0631 -> 0.0539 (torch: 0.0619 -> 0.0531),
  significant and above the 0.005 gate; every assistant domain and prose improve (`bc250_gate/eval6/`, `~/q36/p36-perplexity` @ 629b09c).
- **Gate: PASS.** Both models give pass@1 1.0/1.0 with the identical head. Both run a full 131K context.
- **M=1 decode is equal** (100.1 vs 100.9 t/s, -0.8%). The extra 638 MiB of expert bytes cost no measurable decode speed.
- **The 2K MTP gap is the prompt, not the model.** One traced 256-token run: accepted tokens per spec call 3.58 (S) vs 2.47 (M).
  At the other frontiers the order reverses (one trace over 4 frontiers: S 1.44, M 2.81 per call), and the 4-frontier mean is 132.3 vs 132.0 t/s.
  The greedy continuation differs between the models, so the draft acceptance on one prompt differs. A fair MTP number needs many prompts.
- **Headroom is the cost of BCQ-M.** It has 620 MiB less free UMA at every context. At 131K it falls to 218 MiB free, with 71% more PLE page faults
  (decode 70.9 vs 78.1 t/s). Up to 32K it keeps 874 MiB free. Recommend BCQ-M for <=64K contexts and BCQ-S for long-context use.
- Old baseline for reference (Step 0.4, v4a full q8r head, 0.17 GiB bigger than BCQ-S): 2K decode 96.47, 32K decode 66.69 t/s.
