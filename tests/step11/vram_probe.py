#!/usr/bin/env python3
"""Measure peak CUDA memory of one qronos-retract GPTQ layer on the RTX 3080."""
import os
import sys
import time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
import bcq_quant as Q  # noqa: E402


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    sys.argv = [
        "bcq_quant.py", "--src", os.path.expanduser("~/bcq/src"),
        "--work", os.path.expanduser("~/bcq/work-cal4a"), "gptq",
        "--alloc", "alloc_v4a_cal4a_u8", "--tag", "vramprobe",
        "--bs", "2", "--scales", "u8", "--cb", "gauss",
        "--layers", "18:19", "--skip-eval", "--qronos-retract",
    ]
    Q.main()
    torch.cuda.synchronize()
    print(f"VRAM_PROBE peak_alloc_gib {torch.cuda.max_memory_allocated() / 2**30:.3f} "
          f"peak_reserved_gib {torch.cuda.max_memory_reserved() / 2**30:.3f} "
          f"total_gib {torch.cuda.get_device_properties(0).total_memory / 2**30:.3f} "
          f"wall_s {time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
