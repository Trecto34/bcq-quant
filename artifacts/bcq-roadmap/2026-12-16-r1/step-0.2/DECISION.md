# Step 0.2 — Decision

- STATUS: APPROVED
- Rationale: `tests/eval_pass1/run.py` + manifest add a deterministic 16-task suite (6 static QA, 5 hidden-test code, 5 structured tool/decision) with strict separated grading: QA 6/6 (1.0), generation pass@1 10/10 (code 5/5, tool 5/5), loop_rate 0.0, truncation_rate 0.0, zero harness errors. All 16 raw responses saved and deterministic regrade is byte-identical. Manifest validation confirms no hidden test snippets or answer keys leak into prompts. Baseline ran on BC-250 through SSH (`p36-server`, 13.15 s load, ~96 t/s decode); local inference was not used.
- Next Step: step-0.3
