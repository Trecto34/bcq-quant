#!/usr/bin/env python3
"""Lossless parity gate: compare dumped F32 logits against PyTorch golden_ref.json."""
import json, sys, struct, math
import numpy as np

def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: check_parity.py golden_ref.json logits.bin")
    ref = json.load(open(sys.argv[1]))
    logits = np.fromfile(sys.argv[2], dtype=np.float32)
    ref_ids = ref["top16_ids"]
    ref_vals = np.array(ref["top16_logits"], dtype=np.float32)

    if not np.all(np.isfinite(logits)):
        sys.exit(f"FAIL: non-finite logits ({np.sum(~np.isfinite(logits))})")

    got_top16 = np.argsort(-logits)[:16].tolist()
    got_vals_at_ref = logits[ref_ids]
    diffs = np.abs(got_vals_at_ref - ref_vals)
    top10_match = sum(1 for a, b in zip(got_top16[:10], ref_ids[:10]) if a == b)
    top16_match = sum(1 for a, b in zip(got_top16[:16], ref_ids[:16]) if a == b)
    print(f"top1={got_top16[0]} (ref {ref_ids[0]}) top10_exact={top10_match}/10 top16_exact={top16_match}/16 "
          f"max_diff={diffs.max():.5f} mean_diff={diffs.mean():.5f}")
    if top10_match < 10 or diffs.max() > 0.05:
        print("ref top10:", ref_ids[:10])
        print("got top10:", got_top16[:10])
        sys.exit("FAIL: parity gate exceeded tolerance")
    print("PASS")

if __name__ == "__main__":
    main()
