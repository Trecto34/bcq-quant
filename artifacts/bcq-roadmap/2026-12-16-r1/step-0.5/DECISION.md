# Step 0.5 — Decision

- STATUS: APPROVED
- Rationale: Both target partitions remain above the pre-flight floor after guardrail execution: PC 936.76 GiB free (50.02% free), BC-250 34.05 GiB free (86% used, above the 15 GiB absolute floor needed for the ~14 GiB packs). `tests/disk_hygiene/guard.py` enforces `>=15 GiB` and `>=10%` free and is verified to fail closed (exit 1) when below the floor. Write/read probes succeeded on both partitions. Stale local cache/duplicate qdir/old backup artifacts and remote generated refs were quarantined/removed; all required active BCQ checkpoints were verified present. `disk_hygiene_report.json` records before/after free space, top consumers, moved paths, filesystems, and guard.
- Next Step: Stage 1 Step 1.1 (after Stage 0 completion checkpoint)
