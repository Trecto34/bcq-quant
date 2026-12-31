#!/usr/bin/env python3
"""out.jsonl (Qwen4's own answers with thinking) -> 1) eval tokens + meta, one conversation per chunk; 2) $WORK/corpus.pt = cal4a + 36 own rows.
  cd THINK_DIR; WORK=~/bcq/work-v4 python build_think.py out.jsonl [--partial]     (--partial: self-check only, writes nothing)
The test set is fixed: rebuild it only for a new model, or old scores are not comparable."""
import collections, json, os, re, struct, sys
import jinja2, numpy as np, torch
from tokenizers import Tokenizer
H = os.path.expanduser('~/bcq'); CTX, L, N_OWN = 3072, 2048, 36
tok = Tokenizer.from_file(f'{H}/eval6/tokenizer.json'); tid = tok.token_to_id
IMS, IME, EOT, TH, ETH = map(tid, ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<think>', '</think>'))
SRC = os.path.expanduser(os.environ.get('SRC', f'{H}/src')); TPL = next(p for p in (f'{SRC}/tokenizer-compat/chat_template.jinja', f'{SRC}/chat_template.jinja') if os.path.exists(p))
env = jinja2.Environment(extensions=['jinja2.ext.loopcontrols']); env.filters['tojson'] = lambda v, **k: json.dumps(v, ensure_ascii=False)
def fail(m): raise RuntimeError(m)
tpl = env.from_string(re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', open(TPL).read())); tpl.globals['raise_exception'] = fail

def ids_of(x):
    r, a = x['reasoning'], x['answer']
    if not r and '</think>' in a: r, a = a.split('</think>', 1)
    if not r.strip(): return None
    t = tpl.render(messages=x['messages'] + [{'role': 'assistant', 'content': a, 'reasoning_content': r}], add_generation_prompt=False, tools=None)
    i = tok.encode(t, add_special_tokens=False).ids
    if x['finish'] == 'length':   # a cut answer has no real end token
        while i[-1] != IME: i.pop()
        i.pop()
    return i

def kinds(i):   # 0 prompt or pad, 1 thinking, 2 answer; the thinking starts after the LAST assistant header
    k = np.zeros(len(i), np.int8); a = max(p for p in range(len(i)) if i[p] == TH); e = i.index(ETH, a)
    k[a + 1:e + 1] = 1; k[e + 1:] = 2
    return k

X = [json.loads(l) for l in open(sys.argv[1])]; partial = '--partial' in sys.argv
rows = [(x, i) for x in X if (i := ids_of(x))]
print('samples', len(X), 'usable', len(rows), 'dropped', [x['id'] for x in X if ids_of(x) is None])
ev = sorted((r for r in rows if r[0]['part'] == 'eval'), key=lambda r: r[0]['id']); T = np.full((len(ev), CTX), EOT, np.int32); K = np.zeros((len(ev), CTX), np.int8)
for c, (x, i) in enumerate(ev):
    n = min(len(i), CTX); T[c, :n] = i[:n]; K[c, :n] = kinds(i)[:n]
print('eval chunks', len(ev), collections.Counter(x['domain'] + '-' + x['lang'] for x, _ in ev), 'thinking tokens', int((K == 1).sum()), 'answer tokens', int((K == 2).sum()), 'cut chunks', sum(len(i) > CTX for _, i in ev))
c4 = torch.load(f'{H}/work-cal4a/corpus.pt'); doms = c4['meta']['domains']; ca = [r for r in rows if r[0]['part'] == 'cal']
# the source datasets repeat passages and issues in distant rows: drop a cal conversation that shares > 15% of an eval conversation's 64-token runs.
# agentic is dropped completely: its few rows repeat the eval issues, and cal4a already has SWE rows
runs = lambda i: {tuple(i[p:p + 64]) for p in range(len(i) - 63)}
es = [runs(i) for _, i in ev]; share = lambda i: max(len(e & r) / max(len(e), 1) for r in [runs(i)] for e in es)
bad = [x['id'] for x, i in ca if x['domain'] == 'agentic' or share(i) > .15]; ca = [r for r in ca if r[0]['id'] not in bad]; print('cal dropped for overlap', bad)
own_runs = set().union(*[runs(i) for _, i in ca]); worst = max((round(len(e & own_runs) / max(len(e), 1), 3), x['id']) for e, (x, _) in zip(es, ev)); print('largest eval overlap left', worst); assert worst[0] < .15
flat = [t for _, i in ca for t in i + [EOT]]; lab = [doms.index(x['domain']) for x, i in ca for _ in range(len(i) + 1)]; kf = np.concatenate([np.append(kinds(i), 0) for _, i in ca])
print('cal conversations', len(ca), 'tokens', len(flat), 'full rows', len(flat) // L)
if partial: print(tok.decode(ev[0][1], skip_special_tokens=False)[-500:]); sys.exit()
assert len(flat) >= N_OWN * L, 'not enough own text'
n = N_OWN * L; own = torch.tensor(flat[:n]).view(N_OWN, L).to(c4['calib'].dtype); od = torch.tensor(lab[:n]).view(N_OWN, L).to(c4['calib_dom'].dtype); k = kf[:n]
out = dict(c4, calib=torch.cat([c4['calib'], own]), calib_dom=torch.cat([c4['calib_dom'], od]), meta=dict(c4['meta'], calib=list(c4['meta']['calib']) + ['own'] * N_OWN))
W = os.path.expanduser(os.environ['WORK']); os.makedirs(W, exist_ok=True); torch.save(out, f'{W}/corpus.pt')
open('think.tokens.bin', 'wb').write(b'BCQTOK1\0' + struct.pack('<3i', len(ev), CTX, 1) + T.tobytes()); np.save('think.kind.npy', K)
json.dump({'ctx': CTX, 'first': 1, 'domains': [x['domain'] for x, _ in ev], 'ids': [x['id'] for x, _ in ev], 'lang': [x['lang'] for x, _ in ev], 'tokenizer': f'{H}/eval6/tokenizer.json',
           'source': f'answers with thinking sampled from the BCQ-M pack of this model (T 0.8, top_p 0.95); BF16 teacher {SRC} scores them'}, open('think.meta.json', 'w'), indent=1)
print('own rows: thinking share %.3f answer share %.3f' % ((k == 1).mean(), (k == 2).mean()), 'domains', {doms[int(d)]: int((od == d).sum()) for d in od.unique()}, 'calib', tuple(out['calib'].shape))
