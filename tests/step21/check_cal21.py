#!/usr/bin/env python3
"""Step 2.1 checks: token counts per language/domain, dedupe, eval6 contamination -> calibration_corpus_stats.json."""
import argparse, hashlib, json, os, struct, sys
import numpy as np, torch

def read_tokens(path):
    with open(path, 'rb') as f:
        assert f.read(8) == b'BCQTOK1\0', 'bad eval6 token magic'
        n, ctx, _ = struct.unpack('<3i', f.read(12))
        ids = np.frombuffer(f.read(), np.int32)
    return ids.reshape(n, ctx)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', required=True)
    p.add_argument('--tokens', default=os.path.expanduser('~/bcq/eval6/eval6.tokens.bin'))
    p.add_argument('--out', required=True)
    p.add_argument('--max-run', type=int, default=128)
    p.add_argument('--max-shingle-frac', type=float, default=0.20)
    a = p.parse_args()
    d = torch.load(a.corpus)
    rows, meta = d['rows'].numpy().astype(np.int64), d['meta']
    ev = read_tokens(a.tokens).astype(np.int64)
    k = 32
    anchor = {}
    for ci, c in enumerate(ev):
        for i in range(len(c) - k + 1):
            anchor.setdefault(hash(c[i:i + k].tobytes()), (ci, i))
    ev64 = {hash(c[i:i + 64].tobytes()) for c in ev for i in range(len(c) - 63)}
    runs, frac = [], []
    for r in rows:
        best = 0
        for i in range(len(r) - k + 1):
            loc = anchor.get(hash(r[i:i + k].tobytes()))
            if loc is None: continue
            ci, j = loc; L = k
            while i + L < len(r) and j + L < len(ev[ci]) and r[i + L] == ev[ci][j + L]: L += 1
            best = max(best, L)
        runs.append(best)
        sh = {hash(r[i:i + 64].tobytes()) for i in range(len(r) - 63)}
        frac.append(len(sh & ev64) / max(1, len(sh)))
    # dedupe: exact rows and >=50% 32-shingle containment between selected rows
    seen, contain = set(), 0
    for r in rows:
        sh = {hash(r[i:i + k].tobytes()) for i in range(len(r) - k + 1)}
        if len(sh & seen) >= 0.5 * len(sh): contain += 1
        seen |= sh
    exact_dups = len(rows) - len({hashlib.sha1(r.tobytes()).hexdigest() for r in rows})
    lang, dom = meta['lang'], meta['domain']
    def counts(labels):
        out = {}
        for x in labels: out[x] = out.get(x, 0) + len(rows[0])
        return out
    tot = int(rows.size)
    stats = {
        'corpus': os.path.abspath(a.corpus), 'rows': int(rows.shape[0]), 'len': int(rows.shape[1]),
        'total_tokens': tot, 'n_train': meta['n_train'], 'n_val': meta['n_val'],
        'tokens_per_language': counts(lang), 'tokens_per_domain': counts(dom),
        'share_per_language': {x: round(v / tot, 4) for x, v in counts(lang).items()},
        'share_per_domain': {x: round(v / tot, 4) for x, v in counts(dom).items()},
        'sha1_rows': hashlib.sha1(rows.tobytes()).hexdigest()[:12],
        'dedupe': {'exact_duplicate_rows': exact_dups, 'rows_with_50pct_containment': contain},
        'contamination': {'eval6': os.path.abspath(a.tokens), 'max_run': int(max(runs)),
                          'rows_over_max_run': int(sum(r >= a.max_run for r in runs)),
                          'mean_shared_64shingle_frac': round(float(np.mean(frac)), 4),
                          'max_shared_64shingle_frac': round(float(np.max(frac)), 4),
                          'rows_over_shingle_frac': int(sum(f > a.max_shingle_frac for f in frac)),
                          'shared_32_shingles': int(sum(1 for r in rows for i in range(len(r) - k + 1)
                                                       if hash(r[i:i + k].tobytes()) in anchor)),
                          'shingles': int(sum(len(r) - k + 1 for r in rows))},
        'gate': {'max_run': a.max_run, 'max_shingle_frac': a.max_shingle_frac},
        'meta': {k2: v for k2, v in meta.items() if k2 not in ('lang', 'domain')},
    }
    json.dump(stats, open(a.out, 'w'), indent=1)
    print(json.dumps(stats, indent=1)[:4000])

if __name__ == '__main__':
    main()
