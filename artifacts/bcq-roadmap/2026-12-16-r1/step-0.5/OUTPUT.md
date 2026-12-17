# Step 0.5 — Output

- Observed Metrics:
  - PC workspace `/dev/nvme0n1p2` (`/home/trecto`): before 1,872.77 GiB total / 840.81 used / **936.76 GiB free (50.02%)**; after cleanup **936.76 GiB free (50.02%)**. Write probe OK; guard OK (`ok=true`).
  - BC-250 `/dev/nvme0n1p2` (`/home/server`): before 230 GiB total / 174 used / **34.05 GiB free (86% used)**; after **34.05 GiB free (86% used)**. 16 MiB `dd` write+delete probe OK.
  - Top consumers: PC `~/bcq/src` 106G, `~/bcq/fable/q8_sparse.gguf` 37G, `~/bcq/.venv` 5.7G; remote `/home/server/bcq-models` 86G, `/home/server/models` 30G, `/home/server/bcq-runs` 5.2G, `/home/server/scratch/quarantine` 4.2G.
  - Guard negative test: `--min-free-gib 10000` returned exit 1 (`ok=false`), confirming fail-closed behavior below the floor.
- Cleaned / quarantined:
  - Local: `bcq-eval6/cache` 35 MiB stale cache quarantined copy under `~/bcq/scratch/quarantine`; empty `bcq/packed`; duplicate 19 GiB local `work-cal4a/q_alloc_v4a_cal4a_u8-v4u8` qdir removed (canonical baseline pack remains on BC-250; hashes retained in Step 0.1/0.2); duplicate PC PreonStar worktree/checkout removed; stale `*.e8p.bak` and `*.pre-*` artifacts.
  - Remote: stale generated refs `bcq-runs/fable/fable.ref.bin` (4.0 GiB) and `q36-runs/long-task-quality-20261213/mini12/mini12.ref.bin` (403 MiB) moved to `/home/server/scratch/quarantine/` (off the hot `bcq-models` area). Active packs verified present: `qwen4-35b-bcq-v4a-cal4a-u8` (13G), `thinkingcap-qwen4-35b-a3b-bcq-v3`, `swift-qwen4-35b-a3b-bcq-v3`, `fable5-qwen4-35b-a3b-bcq-v3`, `inkling2-mini-bcq-v1`, `ple/ple_q8_0.gguf`.
- Generated Artifacts:
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.5/PLAN.md`, `OUTPUT.md`, `DECISION.md`
  - `artifacts/bcq-roadmap/2026-12-16-r1/step-0.5/disk_hygiene_report.json`
  - `tests/disk_hygiene/guard.py` (stdlib-only fail-closed pre-flight guard)
- Notes:
  - PC disk did not shrink dramatically from the 19 GiB delete because the deleted qdir was recreated earlier by the duplicate pack run and then removed; the net active footprint is now `~/bcq` 117G. Remote active packs were preserved; remote remains at 86% used (34 GiB free) because 86G of BCQ packs + 30G models are active/approved and PLE is shared (21G).
  - No commits/pushes; worktree remains untracked as before.
