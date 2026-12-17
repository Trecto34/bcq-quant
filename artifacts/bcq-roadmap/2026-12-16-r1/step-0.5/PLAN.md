# Step 0.5 — SSD & Disk Hygiene Guardrail (Prevent Full-Disk Runs)

## PLAN
- Baseline Commit / Artifact: repo commit `9ee6e3cc61b247b4347acfa015a61425ff71aa76`; active targets: PC workspace partition `/dev/nvme0n1p2` (`/home/trecto`) and BC-250 `/dev/nvme0n1p2` (`/home/server` via `ssh server@192.168.3.50`). Pre-flight measurement: PC 1,872.77 GiB total, 840.81 GiB used, 936.76 GiB free (50.02% free); BC-250 230 GiB total, 174 GiB used, 34.05 GiB free (86% used).
- Target Footprint & Hardware Constraints: no heavy model loads in this step; file moves/deletes only. Pre-flight floors: >= 15 GiB free AND >= 10% free on every target partition (`tests/disk_hygiene/guard.py` fails closed otherwise). Largest active model pack is ~14 GiB (BC-250 BCQ packs); remote free 34 GiB is above that pack plus floor.
- Exact Commands:
  - `python3 tests/disk_hygiene/guard.py /home/trecto --min-free-gib 15 --min-free-pct 10 --json`
  - `df -B1 /home/trecto /home/server` + remote `dd if=/dev/zero of=/home/server/scratch/hygiene_test.bin bs=1M count=16` write/delete probe (fails closed on full/read-only)
  - Remote quarantine: move stale generated refs (`fable.ref.bin` 4.0 GiB, `mini12.ref.bin` 403 MiB) to `/home/server/scratch/quarantine/`; keep active packs.
  - Local cleanup: quarantine `bcq-eval6/cache` (35 MiB) copy, remove empty `bcq/packed`, duplicate 19 GiB local `q_alloc_v4a_cal4a_u8-v4u8` qdir (canonical pack remains on BC-250; Step 0.1 hashes preserved), duplicate PC PreonStar checkout/worktree, stale `*.e8p.bak`/`*.pre-*` artifacts.
- APPROVE Gate:
  - Both target partitions stay above the pre-flight floor after cleanup and pass a write/read probe; `df -h` confirms headroom.
  - Stale/unapproved temporary caches, duplicate failed experiment dumps, and old generated logs are cleaned or quarantined off the hot partition; required active checkpoints (`qwen4-35b-bcq-v4a-cal4a-u8` and other BCQ packs) are verified present and not deleted.
  - `disk_hygiene_report.json` records free GiB/percent before and after cleanup, top consumers, pruned/moved paths, active target filesystem, and guard file.
- REJECT Gate:
  - Any target partition falls below the floor or hits near-full/read-only thresholds, a write/read probe fails, a required active checkpoint is missing, or the guard script fails to fail closed below the floor.
