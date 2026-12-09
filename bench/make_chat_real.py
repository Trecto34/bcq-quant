#!/usr/bin/env python3
"""Calibration chat file with real assistant replies (cal2).

The v3 chat_agent calibration rows (rendered_prompts.txt) are prompt-only: every assistant turn is empty, so
experts that fire while the model WRITES replies are under-counted by P1 and pushed to pv2 by P3. This keeps
those agent prompts (tool routing) and adds as many real multi-turn conversations from HuggingFaceTB/smoltalk
(not UltraChat, which eval6 uses) in the same '===== P36_IMATRIX_PROMPT ... =====' format.

  python bench/make_chat_real.py ~/bcq/in/chat.txt ~/bcq/in/chat_real.txt
"""
import os
import random
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

src, dst = sys.argv[1], sys.argv[2]
prompts = open(src, encoding='utf-8', errors='replace').read()
n_prompts = prompts.count('===== P36_IMATRIX_PROMPT')

repo = 'HuggingFaceTB/smoltalk'
files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset')
               if f.startswith('data/all/train') and f.endswith('.parquet'))
assert files, 'smoltalk data/all/train*.parquet not found'
path = hf_hub_download(repo, files[0], repo_type='dataset', cache_dir=os.path.expanduser('~/bcq/hfdata'))
rows = pq.read_table(path, columns=['messages']).to_pylist()
random.Random(0).shuffle(rows)

docs = []
for r in rows:
    msgs = r['messages']
    if not any(m['role'] == 'assistant' and m['content'].strip() for m in msgs):
        continue
    text = ''.join(f"<|im_start|>{m['role']}\n" + ('<think>\n\n</think>\n\n' if m['role'] == 'assistant' else '')
                   + m['content'] + '<|im_end|>\n' for m in msgs)
    if 1500 <= len(text) <= 20000:
        docs.append(text)
    if len(docs) == n_prompts:
        break

with open(dst, 'w', encoding='utf-8') as f:
    f.write(prompts.rstrip('\n') + '\n')
    for i, d in enumerate(docs):
        f.write(f'===== P36_IMATRIX_PROMPT smoltalk-{i} chat =====\n{d}')
print(f'{dst}: {n_prompts} agent prompts + {len(docs)} smoltalk conversations ({files[0]})')
