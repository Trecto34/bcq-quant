# Step 2.1 — Diverse Calibration Set (EN / PT / Code) — OUTPUT

## Numbers (all from `calibration_corpus_stats.json` and the builder logs in this folder)
- Corpus: `~/bcq/work-cal4a/cal21.pt`, **124 rows x 2048 = 253,952 tokens** (108 train / 16 val, val = domain-stratified tail), rows sha1 `11d9cd2cc3fd`.
  - Requested 128 rows; 132 candidates were packed, 2 were dropped by the eval6 contamination filter, 4 more by near-duplicate dedupe, leaving 124.
- Builder log (per source candidates): en_chat 20, en_agent 13, en_tools 13, pt_chat 20, pt_wiki 13, code_py 20, code_sc2 13, math 13, en_wiki 7.
- Token share per language: **en 73.4%**, **pt 26.6%** (planned pt 25%).
- Token share per domain: chat 32.3%, agentic 8.9%, tools 10.5%, general 12.1%, **code 25.8%**, math 10.5% (planned: chat 30%, agentic 10%, tools 10%, general 15%, code 25%, math 10%).
- Sources: ultrachat_200k (train_sft), SWE-agent-trajectories (rows 100+), hermes func_calling (rows 200+), Canarim-Instruct-PTBR, wikipedia pt/en (train), python_code_instructions_18k_alpaca, self-oss-instruct-sc2, OpenR1-Math-220k.
- Dedupe: **0 exact duplicate rows**, **0 rows with >=50% 32-shingle containment** against earlier rows (32-token shingle containment rule, thr 0.5; 4 rows dropped at build).
- eval6 contamination (`~/bcq/eval6/eval6.tokens.bin`, 120 chunks): **longest shared verbatim run 93 tokens** (< 128), **0 rows over 128**, mean shared 64-token shingle frac **0.0015**, max **0.0151** (< 0.20), 0 rows over 0.20, 1720/250108 shared 32-token shingles (0.69%).
- Bucket balance vs plan: every bucket within +/-5 absolute percentage points; PT 26.6% >= 20%, code 25.8% >= 20%; largest single source (pt_chat / code_py / en_chat, ~20 rows each) far below 50%.

## Artifacts
- `calibration_corpus_stats.json` (this folder)
- `tests/step21/make_cal21.py` (builder: fetch+cache, chat template, per-token language/domain labels, dedupe, eval6 run/shingle filter, domain-stratified val tail)
- `tests/step21/check_cal21.py` (independent checker: stats, dedupe, contamination)
- `~/bcq/work-cal4a/cal21.pt` (rows + meta)

## Notes / limits
- Rows are packed per source, so a row never mixes languages/domains; labels are per row, not per token (each row is one source).
- datasets-server pages are cached under `~/bcq-eval6`; the corpus is reproducible from the same cache.
- Not measured: actual downstream effect (that is Step 2.2, intentionally not started).
