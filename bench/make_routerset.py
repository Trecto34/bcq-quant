#!/usr/bin/env python3
"""Router calibration set for 1E: ~400 x 2048-token rows of full conversations, strictly disjoint from eval6.

Router fitting only needs forward activations (no Hessian, no generation), so the rows are plain token ids of
real human/agent conversations packed per source. Against eval6's own sources (tests/eval6/build_eval6.py):

  eval6                      | this set
  hermes func_calling 0-199  | func_calling 200+          (same split, later rows)
  SWE-agent 0-99             | SWE-agent 100+             (same split, later rows)
  ultrachat test_sft 0-199   | ultrachat train_sft 0+     (disjoint split)
  MATH-500 test 0-499        | OpenR1-Math-220k train 0+  (disjoint dataset)
  wikitext-2-raw test        | wikipedia 20231101.en/.pt  (disjoint dataset)
  local q36 source files     | not used

Rows are packed per source, so a row never mixes domains, the held-out block is domain-stratified, and every
row carries its domain. Held-out rows are written last: bcq-quant route treats the tail as validation.

  python3 bench/make_routerset.py --out ~/bcq/work/route_rows.pt --tokens ~/bcq/work/eval6.tokens.bin
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request

import jinja2
import numpy as np
import torch
from tokenizers import Tokenizer

EOT = '<|endoftext|>'
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) eval-builder'}


def fetch(out, dataset, config, split, offset, length=100):
    """One datasets-server page, cached on disk (same fetcher and cache as tests/eval6/build_eval6.py)."""
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    url = 'https://datasets-server.huggingface.co/rows?' + q
    cp = os.path.join(out, 'cache', hashlib.sha1(url.encode()).hexdigest() + '.json')
    if os.path.exists(cp):
        return json.load(open(cp))
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            break
        except Exception as e:
            print(f'  retry {attempt}: {e}', file=sys.stderr)
            time.sleep(2 + 3 * attempt)
    else:
        raise RuntimeError('fetch failed: ' + url)
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    open(cp, 'wb').write(data)
    return json.loads(data)


class Renderer:
    """chat_template.jinja from the model dir, ChatML fallback (same renderer build_eval6.py uses)."""

    def __init__(self, model_dir):
        self.fallback = False
        try:
            env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=['jinja2.ext.loopcontrols'])
            env.filters['tojson'] = lambda v, **k: json.dumps(v, ensure_ascii=False)

            def raise_exception(m):
                raise RuntimeError(m)
            src = open(os.path.join(model_dir, 'chat_template.jinja')).read()
            src = re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', src)  # HF-only assistant-mask tag
            self.tpl = env.from_string(src)
            self.tpl.globals['raise_exception'] = raise_exception
            self.render([{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'yo'}])
        except Exception as e:
            print('chat template failed, using ChatML fallback:', e, file=sys.stderr)
            self.fallback = True

    def render(self, msgs):
        if not self.fallback:
            return self.tpl.render(messages=msgs, add_generation_prompt=False, tools=None)
        return ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

ROLE = {'system': 'system', 'human': 'user', 'gpt': 'assistant', 'tool': 'tool', 'user': 'user',
        'assistant': 'assistant', 'ai': 'assistant', 'model': 'assistant'}
RENDER = {
    'hermes': lambda r: [{'role': ROLE[m['from']], 'content': m['value']} for m in r['conversations']],
    'swe': lambda r: [{'role': ROLE.get(t['role'], 'assistant'), 'content': ((t.get('system_prompt') or t.get('text') or '')
                                                      if t['role'] != 'user' else t['text'][:4000])}
                      for t in r['trajectory']],
    'chat': lambda r: [{'role': ROLE.get(m['role'], 'assistant'), 'content': m['content']} for m in r['messages']],
    'math': lambda r: [{'role': 'user', 'content': r['problem']},
                       {'role': 'assistant', 'content': r['solution']}],
    'wiki': lambda r: r['text'],   # plain text, no chat template
}
# name, domain, dataset, config, split, first row, doc cap, target rows
SOURCES = [
    ('hermes', 'tools', 'NousResearch/hermes-function-calling-v1', 'func_calling', 'train', 200, 900, 150),
    ('swe', 'agentic', 'nebius/SWE-agent-trajectories', 'default', 'train', 100, 200, 120),
    ('chat', 'chat', 'HuggingFaceH4/ultrachat_200k', 'default', 'train_sft', 0, 400, 60),
    ('math', 'math', 'open-r1/OpenR1-Math-220k', 'default', 'train', 0, 300, 40),
    ('wiki_en', 'general', 'wikimedia/wikipedia', '20231101.en', 'train', 0, 200, 20),
    ('wiki_pt', 'general', 'wikimedia/wikipedia', '20231101.pt', 'train', 0, 120, 10),
]
# eval6 row ranges that must not be touched
EVAL6_ROWS = {('NousResearch/hermes-function-calling-v1', 'func_calling', 'train'): 200,
              ('nebius/SWE-agent-trajectories', 'default', 'train'): 100}


def docs(cache, ds, cfg, split, first, cap):
    """Fetch rows 100 at a time (cached on disk) and yield them."""
    got = 0
    while got < cap:
        try:
            j = fetch(cache, ds, cfg, split, first + got, min(100, cap - got))
        except RuntimeError as e:
            print(f'  {ds}: {e}', file=sys.stderr)
            return
        rr = [x['row'] for x in j['rows']]
        if not rr:
            return
        for r in rr:
            yield r
        got += len(rr)


def read_tokens(path):
    with open(path, 'rb') as f:
        assert f.read(8) == b'BCQTOK1\0', 'bad eval6 token magic'
        n, ctx, _ = struct.unpack('<3i', f.read(12))
        ids = np.frombuffer(f.read(), np.int32)
    assert ids.size == n * ctx, f'tokens size {ids.size} != {n}*{ctx}'
    return ids.reshape(n, ctx)


def eval6_runs(rows, ev, k=32):
    """Per row: longest token run it shares with any eval6 chunk, and how many k-token shingles it shares.

    A repeated tool schema or system prompt shows up as a 32-63 token run; a trajectory that appears in both
    sets shows up as hundreds. Rows are dropped on the run length (--max-run), not on any shared shingle."""
    ev = ev.astype(np.int64)
    anchor, seen = {}, {}
    for ci, c in enumerate(ev):
        for i in range(len(c) - k + 1):
            seen.setdefault(hash(c[i:i + k].tobytes()), 1)
            anchor.setdefault(hash(c[i:i + k].tobytes()), (ci, i))
    runs, hits = [], []
    for r in (rows if isinstance(rows, np.ndarray) else np.asarray(rows)):
        best = n = 0
        for i in range(len(r) - k + 1):
            loc = anchor.get(hash(r[i:i + k].tobytes()))
            if loc is None:
                continue
            n += 1
            ci, j = loc
            L = k
            while i + L < len(r) and j + L < len(ev[ci]) and r[i + L] == ev[ci][j + L]:
                L += 1
            best = max(best, L)
        runs.append(best)
        hits.append(n)
    return runs, hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--rows', type=int, default=400)
    p.add_argument('--len', type=int, default=2048)
    p.add_argument('--val-frac', type=float, default=0.125)
    p.add_argument('--max-run', type=int, default=128,
                   help='drop a row whose longest run shared with eval6 is this long (boilerplate stays, copies go)')
    p.add_argument('--cache', default=os.path.expanduser('~/bcq-eval6'))
    p.add_argument('--tokens', default=os.path.expanduser('~/bcq/work/eval6.tokens.bin'))
    p.add_argument('--model-dir', default=os.path.expanduser('~/bcq/src/tokenizer-compat'))
    a = p.parse_args()

    for (ds, cfg, split), used in EVAL6_ROWS.items():
        for s in SOURCES:
            if (s[2], s[3], s[4]) == (ds, cfg, split):
                assert s[5] >= used, f'{s[0]} starts at row {s[5]}, eval6 uses 0-{used - 1}'
    assert not [s for s in SOURCES if s[2] in ('HuggingFaceH4/MATH-500', 'Salesforce/wikitext')]

    tok = Tokenizer.from_file(os.path.join(a.model_dir, 'tokenizer.json'))
    eos = tok.token_to_id(EOT)
    R = Renderer(a.model_dir)
    ev = read_tokens(a.tokens) if os.path.exists(a.tokens) else None
    scale = a.rows / sum(s[7] for s in SOURCES)
    cand, cdom, src_of, report = [], [], [], {}
    for src in SOURCES:                     # candidates at 2x quota: the filter and the rebalance draw from these
        name, domain, ds, cfg, split, first, cap, tgt0 = src
        tgt = max(1, round(tgt0 * scale))
        buf, n, used = [], 0, 0
        for r in docs(a.cache, ds, cfg, split, first, cap):
            used += 1
            msgs = RENDER['wiki' if name.startswith('wiki') else name](r)
            buf += tok.encode(R.render(msgs) if isinstance(msgs, list) else msgs,
                              add_special_tokens=False).ids + [eos]
            while len(buf) >= a.len and n < 2 * tgt:
                cand.append(buf[:a.len])
                cdom.append(domain)
                src_of.append(name)
                buf, n = buf[a.len:], n + 1
            if n >= 2 * tgt:
                break
        report[name] = dict(dataset=ds, config=cfg, split=split, first_row=first, docs=used, cand=n,
                            quota=tgt)

    if ev is not None:
        runs, hits = eval6_runs(cand, ev)
    else:
        runs, hits = [0] * len(cand), [0] * len(cand)
    clean = [i for i, b in enumerate(runs) if b < a.max_run]
    dropped = [i for i in range(len(cand)) if i not in set(clean)]
    print(f'candidates {len(cand)}, dropped {len(dropped)} rows sharing a run >= {a.max_run} tokens with eval6')

    sel = []
    for src in SOURCES:                     # quota in source order
        name = src[0]
        sel += [i for i in clean if src_of[i] == name][:report[name]['quota']]
    spare = [i for i in clean if i not in set(sel)]
    fill = [i for i in spare if i not in set(sel)]
    for i in fill:                          # shortfall (dropped rows) is filled in source order
        if len(sel) >= a.rows:
            break
        sel.append(i)
    sel = sorted(sel)
    if len(sel) < a.rows:
        print(f'WARNING: only {len(sel)}/{a.rows} rows survived', file=sys.stderr)

    rows = [cand[i] for i in sel]
    rowdom = [cdom[i] for i in sel]
    tr, va, per_dom_val = [], [], {}
    for d in dict.fromkeys(rowdom):
        idx = [i for i, x in enumerate(rowdom) if x == d]
        k = max(1, round(len(idx) * a.val_frac))
        tr += idx[:-k]
        va += idx[-k:]
        per_dom_val[d] = k
    order = tr + va
    X = torch.tensor([rows[i] for i in order], dtype=torch.long)
    dom = [rowdom[i] for i in order]
    kept_run = {s[0]: max([runs[sel[j]] for j, x in enumerate(sel) if src_of[x] == s[0]], default=0)
                for s in SOURCES}
    meta = dict(domains=dom, n_train=len(tr), n_val=len(va), val_per_domain=per_dom_val, per_source=report,
                len=a.len, val_frac=a.val_frac, max_run=a.max_run, dropped=dropped,
                kept_max_run=kept_run, sources=[[s[2], s[3], s[4], s[5]] for s in SOURCES])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({'rows': X, 'meta': meta}, a.out)
    sha = hashlib.sha1(open(a.out, 'rb').read()).hexdigest()[:12]
    print(f'wrote {tuple(X.shape)} rows ({len(tr)} train / {len(va)} val) -> {a.out} sha1 {sha}')
    print('row domain share:', {d: round(dom.count(d) / len(dom), 3) for d in dict.fromkeys(dom)})
    print('val per domain:', per_dom_val)
    print('per source:', {k: (v["cand"], v["quota"]) for k, v in report.items()})
    print('longest kept run per source:', kept_run)
    if ev is not None:
        j = [runs[i] for i in sel]
        h = [hits[i] for i in sel]
        print(f'eval6: shared shingles {sum(h)}/{sum(len(r) - 31 for r in rows)} '
              f'({100 * sum(h) / sum(len(r) - 31 for r in rows):.3f}%), longest run {max(j)} tokens, '
              f'rows over 96 tokens: {sum(1 for x in j if x >= 96)}')
        json.dump(dict(max_run=a.max_run, dropped=len(dropped), longest_run=max(j),
                       rows_over_96=sum(1 for x in j if x >= 96), shared_shingles=sum(h),
                       shingles=sum(len(r) - 31 for r in rows), eval6=a.tokens, sha1=sha),
                  open(a.out + '.disjoint.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
