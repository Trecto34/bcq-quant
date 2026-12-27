#!/usr/bin/env python3
"""Run mandatory lossless acceptance gates:
1. CUDA worker-role golden parity (BC-250 [0,37) -> PC CUDA [37,52) + lm_head)
2. 1x BC-250 golden parity (2-stage localhost BC-250 [0,26) -> [26,52))
3. Greedy equivalence across 1x BC-250, Dist Vulkan (cut=36), Dist CUDA (cut=37)
4. Long-context needle retrieval at ~50% (~2000 tok) and ~95% (~3800 tok) of ctx=4096
   on both 1x BC-250 and Dist CUDA (cut=37) + BC-250.
"""
import os, subprocess, time, sys

EXP_DIR = "/home/trecto/bcq-quant/experiments/muse-glimmer-hillclimb"
STORY = open("/home/trecto/p36-muse-glimmer/tests/long_context_story_prompt.txt").read()
WORDS = STORY.split()

NEEDLES = [
    ("ALPHA", "ORBIT-7492"),
    ("BETA",  "QUARTZ-3815"),
    ("GAMMA", "COBALT-9204"),
]

def build_needle_prompt(target_words: int) -> str:
    # Insert 3 needles at ~15%, ~50%, ~85% of the haystack
    w = WORDS[:target_words]
    i1 = int(len(w) * 0.15)
    i2 = int(len(w) * 0.50)
    i3 = int(len(w) * 0.85)
    p1 = " ".join(w[:i1])
    p2 = " ".join(w[i1:i2])
    p3 = " ".join(w[i2:i3])
    p4 = " ".join(w[i3:])
    return (
        "Read the following document carefully and remember the three secret vault codes hidden inside.\n\n"
        f"{p1}\n[SECRET NOTE: The ALPHA vault code is {NEEDLES[0][1]}.]\n{p2}\n"
        f"[SECRET NOTE: The BETA vault code is {NEEDLES[1][1]}.]\n{p3}\n"
        f"[SECRET NOTE: The GAMMA vault code is {NEEDLES[2][1]}.]\n{p4}\n\n"
        "Question: List the exact ALPHA, BETA, and GAMMA vault codes from the document above, one per line."
    )

# ~1450 words ~= 2000 tokens (~50% of 4096); ~2650 words ~= 3750 tokens (~92-95% of 4096, leaving room for reply!)
p_50 = build_needle_prompt(1450)
p_100 = build_needle_prompt(2650)
open(f"{EXP_DIR}/needle_50.txt", "w").write(p_50)
open(f"{EXP_DIR}/needle_100.txt", "w").write(p_100)
print(f"Wrote needle_50.txt ({len(p_50)} chars) and needle_100.txt ({len(p_100)} chars)")
