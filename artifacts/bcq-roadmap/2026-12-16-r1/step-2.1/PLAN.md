# Step 2.1 — Build Diverse Calibration Set (EN / PT / Code)

## PLAN
- Baseline / inputs: model `~/bcq/src` + `tokenizer-compat` (local BPE); existing cal4a corpus `~/bcq/work-cal4a/corpus.pt` (71 calib rows: chat_agent 18, code 14, docs_local 6, reasoning 10, multilingual 10, wiki_en 6, swe 7) as the reference point to diversify; eval6 (`~/bcq/eval6/eval6.tokens.bin`, 120 chunks x 2048) is the contamination target.
- Target footprint: corpus only (no GPU weights); produced rows are token ids, a few MB. Disk guard `tests/disk_hygiene/guard.py` (>=15 GiB and >=10% free) before writing.
- Exact commands:
  - `~/bcq/.venv/bin/python tests/step21/make_cal21.py --out ~/bcq/work-cal4a/cal21.pt --rows 128 --len 2048 --tokens ~/bcq/eval6/eval6.tokens.bin --model-dir ~/bcq/src/tokenizer-compat --cache ~/bcq-eval6`
  - `~/bcq/.venv/bin/python tests/step21/check_cal21.py --corpus ~/bcq/work-cal4a/cal21.pt --tokens ~/bcq/eval6/eval6.tokens.bin --out artifacts/bcq-roadmap/2026-12-16-r1/step-2.1/calibration_corpus_stats.json`
- Construction:
  - Sources (same datasets-server fetcher+cache as `bench/make_routerset.py` / `tests/eval6/build_eval6.py`), target token shares: EN chat/tools/agentic 35%, PT (wiki + PT instruct/chat) 25%, code 25%, math 10%, other/general 5%. Both wiki_en and wiki_pt are drawn from splits disjoint from eval6 (eval6 uses wikitext-2 test / wikipedia test rows; we take train rows).
  - Per-token language/domain labels via the source map, so the stats are token-count based, not row-count based.
  - Dedupe: exact 32-token shingle hashing; a candidate row whose shingle set is >=50% already covered by an earlier row (within the new set) is dropped; exact duplicate rows dropped.
  - Contamination vs eval6: same rule as the 1.4 corpus builder: drop a row whose longest contiguous token run shared with any eval6 chunk is >= 128 tokens (verbatim copies / trajectories); report shared-shingle fraction (32-127 token boilerplate is allowed but reported). Also drop any row whose 64-token shingle set overlaps eval6 by more than 20% (belt and braces for heavily templated prompts).
- APPROVE Gate (numbers):
  - `calibration_corpus_stats.json` written and self-consistent (row counts x 2048 == total tokens; per-language and per-domain sums equal total).
  - Balance: every target bucket within +/-5 percentage points (absolute) of its planned token share; PT >= 20% and code >= 20% of tokens; no single source > 50%.
  - Contamination: 0 rows with a shared eval6 run >= 128 tokens; shared 32-token shingle fraction < 5% of corpus shingles; no row with >20% of its 64-token shingles in eval6.
  - Dedupe: 0 duplicate rows; 0 pairs with >=50% shingle containment (measured on the final selection).
  - Held-out tail: last 12.5% of rows (domain-stratified) reserved as validation.
- REJECT Gate:
  - Any eval6 verbatim run >= 128 tokens in the final set, shared-shingle fraction >= 5%, duplicate/containment check failing, or a bucket off by more than 5 points after rebalancing.

## STATUS: done (see OUTPUT.md / DECISION.md)
