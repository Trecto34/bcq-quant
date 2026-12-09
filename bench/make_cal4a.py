#!/usr/bin/env python3
"""cal4a corpus: cal2's exact calib/eval rows + cal3's SWE-agent trajectories, with per-token domain labels.

P3's domain-max routing term needs to know which domain every calibration token came from. cal2 packs
agent prompts and SmolTalk chats into the same 2048-token rows, so the labels are per token: this rebuilds
cal2's chat_agent packing (same seed, same tokenizer) with labels and asserts it matches cal2's corpus.pt.
SWE rows come from cal3's chat_gen.txt 'swe-*' docs only (real trajectory prefix + one generated next
decision); cal3's generated chat/agent/tools replies are left out. The SWE token count matches what cal3's
own calibration rows held (its 18 chat_agent rows, same seed), rounded up to whole rows.

  python bench/make_cal4a.py --cal2 ~/bcq/work-cal2 --chat-real ~/bcq/in/chat_real.txt \
      --chat-gen ~/bcq/in/chat_gen.txt --src ~/bcq/src --out ~/bcq/work-cal4a
"""
import argparse, math, os

import numpy as np
import torch
from transformers import AutoTokenizer

DOMAINS = ['chat', 'agentic', 'math', 'tools', 'code', 'general']
KIND = {  # chat_real.txt / chat_gen.txt header kind -> domain
    'chat': 'chat', 'language': 'chat', 'translation': 'chat', 'general': 'chat', 'long_context': 'chat', 'smol': 'chat',
    'agent': 'tools', 'tools': 'tools',
    'source': 'code', 'programming': 'code', 'algorithms': 'code',
    'eval_reasoning': 'math',
    'swe': 'agentic',
}
ROW_DOMAIN = {'code': 'code', 'reasoning': 'math', 'docs_local': 'general', 'multilingual': 'general', 'wiki_en': 'general'}


def read_docs(path, gen):
    """[(domain, text)] in file order, split exactly as cmd_corpus splits."""
    out = []
    for x in open(path, encoding='utf-8', errors='replace').read().split('===== P36_IMATRIX_PROMPT')[1:]:
        head = x.split('=====\n', 1)[0].split()
        kind = head[0].rsplit('-', 1)[0] if gen else (head[1] if len(head) > 1 else '')
        # a body that quotes the marker splits into a stray fragment: it belongs to the previous doc
        out.append((KIND.get(kind) or out[-1][0], x.split('=====\n', 1)[-1]))
    return out


def pack(tok, eos, docs, n_rows, L):
    """cmd_corpus.pack with a parallel per-token domain label."""
    out, lab, cur, cl = [], [], [], []
    for d, text in docs:
        ids = tok(text, add_special_tokens=False)['input_ids'] + [eos]
        cur += ids
        cl += [DOMAINS.index(d)] * len(ids)
        while len(cur) >= L:
            out.append(cur[:L]); lab.append(cl[:L])
            cur, cl = cur[L:], cl[L:]
            if len(out) == n_rows:
                return out, lab
    raise SystemExit(f'not enough text for {n_rows} rows of {L}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cal2', required=True)
    p.add_argument('--chat-real', required=True)
    p.add_argument('--chat-gen', required=True)
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(os.path.join(a.src, 'tokenizer-compat'))
    eos = tok.convert_tokens_to_ids('<|endoftext|>')
    c2 = torch.load(f'{a.cal2}/corpus.pt')
    calib, meta = c2['calib'], c2['meta']
    L = calib.shape[1]
    n_ca = meta['calib'].count('chat_agent')
    assert meta['calib'][:n_ca] == ['chat_agent'] * n_ca, 'cmd_corpus puts chat_agent rows first'

    # 1) cal2 chat_agent rows: same rng stream as cmd_corpus (chat_agent is its first shuffle)
    docs = read_docs(a.chat_real, gen=False)
    np.random.default_rng(0).shuffle(docs)
    rows, lab = pack(tok, eos, docs[:len(docs) // 2], n_ca, L)
    assert torch.equal(torch.tensor(rows), calib[:n_ca]), 'labelled repack differs from cal2 corpus.pt'
    dom = torch.empty_like(calib, dtype=torch.int8)
    dom[:n_ca] = torch.tensor(lab, dtype=torch.int8)
    for r in range(n_ca, len(calib)):
        dom[r] = DOMAINS.index(ROW_DOMAIN[meta['calib'][r]])

    # 2) how many SWE tokens cal3 calibrated on (cal3 chat_agent = chat_gen.txt, same seed and quota)
    gdocs = read_docs(a.chat_gen, gen=True)
    g = list(gdocs)
    np.random.default_rng(0).shuffle(g)
    _, glab = pack(tok, eos, g[:len(g) // 2], n_ca, L)
    swe_tok = sum(x == DOMAINS.index('agentic') for r in glab for x in r)
    n_swe = math.ceil(swe_tok / L)

    # 3) SWE rows from all 40 swe docs (rows 100+ of nebius/SWE-agent-trajectories: disjoint from eval6)
    swe = [d for d in gdocs if d[0] == 'agentic']
    srows, slab = pack(tok, eos, swe, n_swe, L)
    calib = torch.cat([calib, torch.tensor(srows)])
    dom = torch.cat([dom, torch.tensor(slab, dtype=torch.int8)])
    meta = dict(meta, calib=meta['calib'] + ['swe'] * n_swe, domains=DOMAINS)
    os.makedirs(a.out, exist_ok=True)
    torch.save({'calib': calib, 'eval': c2['eval'], 'meta': meta, 'calib_dom': dom}, f'{a.out}/corpus.pt')
    share = {d: round((dom == i).float().mean().item(), 4) for i, d in enumerate(DOMAINS)}
    print(f'cal3 calibrated on {swe_tok} SWE tokens -> {n_swe} SWE rows; calib {tuple(calib.shape)}; token share {share}')


if __name__ == '__main__':
    main()
