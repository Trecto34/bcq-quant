# Step 2.1 — Diverse Calibration Set (EN / PT / Code) — DECISION

## STATUS: APPROVED

- Rationale: `calibration_corpus_stats.json` is self-consistent (124 rows x 2048 = 253,952 tokens; language and domain sums equal the total), balanced (pt 26.6% >= 20%, code 25.8% >= 20%, every bucket within +/-5 points of plan, no source near 50%), deduplicated (0 exact duplicates, 0 rows with >=50% containment) and clean of eval6 leakage (longest shared run 93 < 128 tokens, 0 rows over the run gate, mean shared 64-token shingle fraction 0.15%, max 1.5% < 20%).
- The corpus is built from datasets/splits/row ranges disjoint from eval6 (later rows of the same splits, disjoint splits, disjoint datasets) and was filtered against eval6 at the row level, so no APPROVE-gate item failed and no REJECT-gate item triggered.
- Kept corpus: `~/bcq/work-cal4a/cal21.pt` (rows sha1 `11d9cd2cc3fd`); tooling `tests/step21/make_cal21.py`, `tests/step21/check_cal21.py`.
- Next: Step 2.2 (memory-safe codebook/scale recovery with BARQ balancing) is NOT started in this session (hard stop requested). The corpus is the input for it.
