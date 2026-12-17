#!/usr/bin/env python3
"""Step 2.1: diverse calibration set (EN / PT / code / math) with dedupe and eval6 contamination checks.

Same datasets-server fetcher and on-disk cache as bench/make_routerset.py and tests/eval6/build_eval6.py, same
chat template renderer. Every source is disjoint from eval6 (later rows / disjoint splits / disjoint datasets),
per-token language+domain labels come from the source map, and a row is dropped when it shares a >=128-token
verbatim run with eval6, or when >=20% of its 64-token shingles appear in eval6, or when >=50% of its 32-token
shingles are already covered by an earlier row (near-duplicate).

  python tests/step21/make_cal21.py --out ~/bcq/work-cal4a/cal21.pt --rows 128
"""
import argparse, hashlib, json, os, re, sys, time, urllib.parse, urllib.request
import jinja2, numpy as np, torch
from tokenizers import Tokenizer

EOT = '<|endoftext|>'
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) cal-builder'}

def fetch(cache, ds, cfg, split, offset, length=100):
    q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=offset, length=length))
    url = 'https://datasets-server.huggingface.co/rows?' + q
    cp = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + '.json')
    if os.path.exists(cp):
        return json.load(open(cp))
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            break
        except Exception as e:
            print(f'  retry {attempt}: {e}', file=sys.stderr); time.sleep(2 + 3 * attempt)
    else:
        raise RuntimeError('fetch failed: ' + url)
    os.makedirs(cache, exist_ok=True)
    open(cp, 'wb').write(data)
    return json.loads(data)

class Renderer:
    """chat_template.jinja from the model dir, ChatML fallback (same as make_routerset.py)."""
    def __init__(self, model_dir):
        self.fallback = False
        try:
            env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=['jinja2.ext.loopcontrols'])
            env.filters['tojson'] = lambda v, **k: json.dumps(v, ensure_ascii=False)
            def raise_exception(m): raise RuntimeError(m)
            src = re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', open(os.path.join(model_dir, 'chat_template.jinja')).read())
            self.tpl = env.from_string(src); self.tpl.globals['raise_exception'] = raise_exception
            self.render([{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'yo'}])
        except Exception as e:
            print('chat template failed, using ChatML fallback:', e, file=sys.stderr); self.fallback = True
    def render(self, msgs):
        if not self.fallback:
            return self.tpl.render(messages=msgs, add_generation_prompt=False, tools=None)
        return ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

ROLE = {'system': 'system', 'human': 'user', 'gpt': 'assistant', 'tool': 'tool', 'user': 'user',
        'assistant': 'assistant', 'ai': 'assistant', 'model': 'assistant'}
def chat(r, key='messages'):
    if 'trajectory' in r:   # SWE-agent rows (same renderer as make_routerset.py)
        return [{'role': ROLE.get(t['role'], 'assistant'),
                 'content': ((t.get('system_prompt') or t.get('text') or '') if t['role'] != 'user' else t['text'][:4000])}
                for t in r['trajectory']]
    ms = r[key] if key in r else r['conversations']
    return [{'role': ROLE.get(m.get('role') or m.get('from'), 'assistant'), 'content': m.get('content') or m.get('value') or ''} for m in ms]

# name, lang, domain, dataset, config, split, first row, doc cap, token share
SOURCES = [
    ('en_chat',  'en', 'chat',    'HuggingFaceH4/ultrachat_200k', 'default', 'train_sft', 0, 400, 0.15),
    ('en_agent', 'en', 'agentic', 'nebius/SWE-agent-trajectories', 'default', 'train', 100, 200, 0.10),
    ('en_tools', 'en', 'tools',   'NousResearch/hermes-function-calling-v1', 'func_calling', 'train', 200, 900, 0.10),
    ('pt_chat',  'pt', 'chat',    'dominguesm/Canarim-Instruct-PTBR-Dataset', 'default', 'train', 0, 2000, 0.15),
    ('pt_wiki',  'pt', 'general', 'wikimedia/wikipedia', '20231101.pt', 'train', 500, 200, 0.10),
    ('code_py',  'en', 'code',    'iamtarun/python_code_instructions_18k_alpaca', 'default', 'train', 0, 4000, 0.15),
    ('code_sc2', 'en', 'code',    'bigcode/self-oss-instruct-sc2-exec-filter-50k', 'default', 'train', 0, 3000, 0.10),
    ('math',     'en', 'math',    'open-r1/OpenR1-Math-220k', 'default', 'train', 0, 300, 0.10),
    ('en_wiki',  'en', 'general', 'wikimedia/wikipedia', '20231101.en', 'train', 500, 200, 0.05),
]

def read_tokens(path):
    import struct
    with open(path, 'rb') as f:
        assert f.read(8) == b'BCQTOK1\0', 'bad eval6 token magic'
        n, ctx, _ = struct.unpack('<3i', f.read(12))
        ids = np.frombuffer(f.read(), np.int32)
    return ids.reshape(n, ctx)

def runs_vs_eval6(rows, ev, k=32):
    """Per row: longest verbatim run shared with eval6, and fraction of 64-token shingles present in eval6."""
    ev = ev.astype(np.int64)
    anchor = {}
    for ci, c in enumerate(ev):
        for i in range(len(c) - k + 1):
            anchor.setdefault(hash(c[i:i + k].tobytes()), (ci, i))
    ev64 = set()
    for c in ev:
        for i in range(len(c) - 63):
            ev64.add(hash(c[i:i + 64].tobytes()))
    runs, frac = [], []
    for r in rows:
        r = np.asarray(r); best = 0
        for i in range(len(r) - k + 1):
            loc = anchor.get(hash(r[i:i + k].tobytes()))
            if loc is None: continue
            ci, j = loc; L = k
            while i + L < len(r) and j + L < len(ev[ci]) and r[i + L] == ev[ci][j + L]: L += 1
            best = max(best, L)
        runs.append(best)
        sh = {hash(r[i:i + 64].tobytes()) for i in range(len(r) - 63)}
        frac.append(len(sh & ev64) / max(1, len(sh)))
    return runs, frac

def dedupe(rows, k=32, thr=0.5):
    seen, keep, dropped = set(), [], 0
    for r in map(np.asarray, rows):
        sh = {hash(r[i:i + k].tobytes()) for i in range(len(r) - k + 1)}
        if len(sh & seen) >= thr * len(sh):
            dropped += 1; continue
        seen |= sh; keep.append(r)
    return keep, dropped

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--len', type=int, default=2048)
    p.add_argument('--val-frac', type=float, default=0.125)
    p.add_argument('--max-run', type=int, default=128)
    p.add_argument('--max-shingle-frac', type=float, default=0.20)
    p.add_argument('--tokens', default=os.path.expanduser('~/bcq/eval6/eval6.tokens.bin'))
    p.add_argument('--cache', default=os.path.expanduser('~/bcq-eval6'))
    p.add_argument('--model-dir', default=os.path.expanduser('~/bcq/src/tokenizer-compat'))
    a = p.parse_args()
    tok = Tokenizer.from_file(os.path.join(a.model_dir, 'tokenizer.json'))
    eos = tok.token_to_id(EOT)
    R = Renderer(a.model_dir)
    ev = read_tokens(a.tokens)
    total = a.rows * a.len
    cand, lang, dom, src_of = [], [], [], []
    for name, lg, dm, ds, cfg, split, first, cap, share in SOURCES:
        want = int(round(total * share)); buf, got = [], 0
        for off in range(first, first + cap, 100):
            try:
                j = fetch(a.cache, ds, cfg, split, off, min(100, first + cap - off))
            except RuntimeError as e:
                print(f'  {name}: {e}', file=sys.stderr); break
            for x in j['rows']:
                r = x['row']
                if 'wiki' in name:
                    txt = r['text']
                elif name == 'math':
                    gen = (r.get('generations') or [None])[0] or r.get('solution') or ''
                    txt = f'<|im_start|>user\n{r["problem"]}<|im_end|>\n<|im_start|>assistant\n{gen}<|im_end|>\n'
                elif name in ('pt_chat', 'code_py'):
                    q = r['instruction'] + (('\n' + r['input']) if r.get('input') else '')
                    txt = R.render([{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r['output']}])
                elif name == 'code_sc2':
                    txt = R.render([{'role': 'user', 'content': r['instruction']}, {'role': 'assistant', 'content': r['response']}])
                else:
                    txt = R.render(chat(r))
                buf += tok.encode(txt, add_special_tokens=False).ids + [eos]
                while len(buf) >= a.len and got < want // a.len + 1:
                    cand.append(buf[:a.len]); lang.append(lg); dom.append(dm); src_of.append(name); buf = buf[a.len:]; got += 1
            if got >= want // a.len + 1: break
        print(f'{name}: candidates {got}')
    runs, frac = runs_vs_eval6(cand, ev)
    clean = [i for i in range(len(cand)) if runs[i] < a.max_run and frac[i] <= a.max_shingle_frac]
    print(f'candidates {len(cand)}, dropped {len(cand) - len(clean)} (run>={a.max_run} or shingle>{a.max_shingle_frac:.2f})')
    # quota per source, then dedupe, then fill
    sel = []
    for name, *_ in SOURCES:
        share = [s[8] for s in SOURCES if s[0] == name][0]
        idx = [i for i in clean if src_of[i] == name]
        sel += idx[:max(1, round(a.rows * share))]
    rest = [i for i in clean if i not in set(sel)]
    sel += rest[:max(0, a.rows - len(sel))]
    sel.sort()
    rows, kd = dedupe([cand[i] for i in sel])
    if len(rows) > a.rows:
        rows = rows[:a.rows]
    elif len(rows) < a.rows:
        print(f'WARNING: only {len(rows)}/{a.rows} rows survived', file=sys.stderr)
    rowdom = [dom[i] for i in sel][:len(rows)]
    rowlang = [lang[i] for i in sel][:len(rows)]
    tr, va = [], []
    for d in dict.fromkeys(rowdom):
        idx = [i for i, x in enumerate(rowdom) if x == d]
        k = max(1, round(len(idx) * a.val_frac)); tr += idx[:-k]; va += idx[-k:]
    order = tr + va
    X = torch.tensor([rows[i] for i in order], dtype=torch.long)
    meta = dict(sources=[[s[2], s[3], s[4], s[5]] for s in SOURCES], lang=[rowlang[i] for i in order],
                domain=[rowdom[i] for i in order], n_train=len(tr), n_val=len(va), len=a.len,
                val_frac=a.val_frac, max_run=a.max_run, max_shingle_frac=a.max_shingle_frac, dedup_dropped=kd,
                kept_max_run=max(runs[i] for i in sel) if sel else 0,
                kept_shingle_frac=sum(frac[i] for i in sel) / max(1, len(sel)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({'rows': X, 'meta': meta}, a.out)
    print(f'wrote {tuple(X.shape)} rows ({len(tr)} train / {len(va)} val) -> {a.out}')

if __name__ == '__main__':
    main()
