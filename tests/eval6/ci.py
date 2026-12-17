#!/usr/bin/env python3
"""Deterministic bootstrap CIs for eval6 (stdlib only).

Paired difference (same tokens, chunks paired; resamples chunks with replacement inside each
domain so the domain mix stays fixed):
    python3 tests/eval6/ci.py META.json TOKENS.bin A.kl B.kl [--raw] [--min-delta 0.005]

Gate: a difference is `significant` only when the 95% percentile CI excludes 0 AND
|mean(A) - mean(B)| >= --min-delta (default 0.005). Fixed seed 0, 4000 resamples.

Baseline summary JSON (assistant KL, non-chat KLD, WikiText-2 PPL, each with 95% bootstrap CI):
    python3 tests/eval6/ci.py --summary META.json TOKENS.bin STUDENT.kl \
        --qdir QDIR --ref REF.bin [--seed 0] [--boot 4000] [--out FILE]
"""
import argparse
import array
import hashlib
import json
import math
import mmap
import random
import struct
import sys


def kl_of(path):
    d = open(path, 'rb').read()
    return struct.unpack(f'<{len(d) // 4}f', d)[0::4]


def load_mask(meta, tokf):
    ctx, first = meta['ctx'], meta['first']
    nc = len(meta['domains'])
    per = ctx - first
    tj = json.load(open(meta.get('tokenizer', '/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json')))
    sp = {t['content']: t['id'] for t in tj['added_tokens']}
    IMS, IME, AS = sp['<|im_start|>'], sp['<|im_end|>'], tj['model']['vocab']['assistant']
    tb = open(tokf, 'rb').read()
    T = array.array('i')
    T.frombytes(tb[20:])
    mask = []
    for c in range(nc):
        t, on, row = T[c * ctx:(c + 1) * ctx], -1, [False] * per
        for p in range(1, ctx):
            if t[p - 1] == IMS:
                on = p + 2 if t[p] == AS else -1
            elif on >= 0 and p >= on:
                if p >= first:
                    row[p - first] = True
                if t[p] == IME:
                    on = -1
        mask.append(row)
    return mask


def pct(sorted_vals):
    n = len(sorted_vals)
    return [sorted_vals[int(0.025 * n)], sorted_vals[int(0.975 * n) - 1]]


def bootstrap_idx_mean(S, strata, seed, boot):
    """Stratified chunk bootstrap for mean(S[c][0] / S[c][2])."""
    rng = random.Random(seed)
    vals = []
    for _ in range(boot):
        sa = n = 0
        for v in strata.values():
            for _ in v:
                s = S[rng.choice(v)]
                sa += s[0]
                n += s[1]
        vals.append(sa / n)
    vals.sort()
    return pct(vals)


def paired_main(args):
    m = json.load(open(args.meta))
    per = m['ctx'] - m['first']
    A, B = kl_of(args.a), kl_of(args.b)
    assert len(A) == len(B), 'dumps cover different chunk counts'
    nc = len(A) // per
    doms = m['domains'][:nc]
    if args.raw:
        mask = [[True] * per for _ in range(nc)]
    else:
        mask = load_mask(m, args.tokens)
    S = [(sum(A[c * per + i] for i in range(per) if mask[c][i]),
          sum(B[c * per + i] for i in range(per) if mask[c][i]),
          sum(mask[c])) for c in range(nc)]
    strata = {}
    for c, d in enumerate(doms):
        if S[c][2]:
            strata.setdefault(d, []).append(c)

    def delta(idx):
        sa = sum(S[c][0] for c in idx)
        sb = sum(S[c][1] for c in idx)
        n = sum(S[c][2] for c in idx)
        return (sa - sb) / n, sa / n, sb / n

    d0, a0, b0 = delta([c for v in strata.values() for c in v])
    rng = random.Random(args.seed)
    boot = sorted(delta([rng.choice(v) for v in strata.values() for _ in v])[0] for _ in range(args.boot))
    lo, hi = pct(boot)
    verdict = 'noise' if lo <= 0 <= hi or d0 == 0 else ('below_gate' if abs(d0) < args.min_delta else 'significant')
    print(f'{"raw" if args.raw else "assistant"} KL  A {a0:.4f}  B {b0:.4f}  A-B {d0:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]'
          f'  {verdict}  ({sum(len(v) for v in strata.values())} chunks; gate |d|>={args.min_delta:g})')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def summary_main(args):
    m = json.load(open(args.meta))
    ctx, first = m['ctx'], m['first']
    per = ctx - first
    nc = len(m['domains'])
    d = open(args.a, 'rb').read()
    n = len(d) // 16
    vals = struct.unpack(f'<{4 * n}f', d)
    KL, NLQ = vals[0::4], vals[1::4]
    assert n == nc * per, f'dump has {n} records, expected {nc * per}'
    mask = load_mask(m, args.tokens)

    # 1) Assistant-turn KL: chunk-stratified bootstrap.
    S = [(sum(KL[c * per + i] for i in range(per) if mask[c][i]), sum(mask[c])) for c in range(nc)]
    strata = {}
    for c, dom in enumerate(m['domains']):
        if S[c][1]:
            strata.setdefault(dom, []).append(c)
    a0 = sum(s[0] for s in S) / sum(s[1] for s in S)
    alo, ahi = bootstrap_idx_mean(S, strata, args.seed, args.boot)
    asst = {
        'value': round(a0, 6), 'ci95': [round(alo, 6), round(ahi, 6)], 'ci_width': round(ahi - alo, 6),
        'tokens': sum(s[1] for s in S), 'chunks': sum(len(v) for v in strata.values()),
        'strata': {k: len(v) for k, v in strata.items()},
    }

    # 2) Non-chat KLD (P4 GPTQ 24 non-chat rows): bootstrap rows 8..31.
    kd = json.load(open(f'{args.qdir}/kld.json'))
    rows = kd['kld_per_row'][8:32]
    assert len(rows) == 24 and abs(sum(rows) / 24 - kd['kld_non_chat_prompt']) < 1e-6
    k0 = sum(rows) / len(rows)
    rng = random.Random(args.seed)
    kb = sorted(sum(rng.choice(rows) for _ in rows) / len(rows) for _ in range(args.boot))
    klo, khi = pct(kb)
    nonchat = {
        'value': round(k0, 6), 'ci95': [round(klo, 6), round(khi, 6)], 'ci_width': round(khi - klo, 6),
        'rows': 24, 'source': 'kld.json kld_per_row[8:32] (kld_non_chat_prompt)',
    }

    # 3) WikiText-2 PPL on eval6 prose chunks (BCQ + BF16 teacher).
    prose = [c for c, dom in enumerate(m['domains']) if dom == 'prose']
    assert prose, 'no prose (WikiText-2) chunks in meta'
    rs = 8 * 4096 + 4
    with open(args.ref, 'rb') as f:
        assert f.read(8) == b'BCQREF1\0'
        K, nv, nrec = struct.unpack('<3i', f.read(12))
        rs = 8 * K + 4
        assert nrec == n, f'ref has {nrec} records, dump has {n}'
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        qsum, tsum = [], []
        for c in prose:
            qs = sum(NLQ[c * per:(c + 1) * per])
            ts = 0.0
            for i in range(c * per, (c + 1) * per):
                ts += -struct.unpack_from('<f', mm, 20 + i * rs + 8 * K)[0]
            qsum.append(qs)
            tsum.append(ts)
        mm.close()

    def ppl_ci(sums):
        p0 = math.exp(sum(sums) / (len(sums) * per))
        rng = random.Random(args.seed)
        b = sorted(math.exp(sum(rng.choice(sums) for _ in sums) / (len(sums) * per)) for _ in range(args.boot))
        lo, hi = pct(b)
        return p0, lo, hi

    qp, qlo, qhi = ppl_ci(qsum)
    tp, tlo, thi = ppl_ci(tsum)
    wiki = {
        'value': round(qp, 6), 'ci95': [round(qlo, 6), round(qhi, 6)], 'ci_width': round(qhi - qlo, 6),
        'chunks': len(prose), 'tokens': len(prose) * per,
        'bf16_value': round(tp, 6), 'bf16_ci95': [round(tlo, 6), round(thi, 6)],
        'bf16_ci_width': round(thi - tlo, 6),
    }

    out = {
        'step': '0.1',
        'baseline': 'v4a-cal4a-u8',
        'seed': args.seed, 'bootstrap_resamples': args.boot, 'ci_level': 0.95,
        'assistant_kl': asst,
        'non_chat_kld': nonchat,
        'wikitext2_ppl': wiki,
        'gate': {
            'min_delta_assistant_kl': args.min_delta,
            'rule': 'paired 95% CI excludes 0 AND |mean(A)-mean(B)| >= min_delta; otherwise noise/below_gate',
        },
        'inputs': {
            'meta': {'path': args.meta, 'sha256': sha256(args.meta)},
            'tokens': {'path': args.tokens, 'sha256': sha256(args.tokens)},
            'dump': {'path': args.a, 'sha256': sha256(args.a)},
            'tokenizer': {'path': m.get('tokenizer'), 'sha256': sha256(m.get('tokenizer'))},
            'ref': {'path': args.ref},
            'qdir': args.qdir,
        },
    }
    s = json.dumps(out, indent=2) + '\n'
    if args.out:
        open(args.out, 'w').write(s)
    print(s, end='')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('meta')
    p.add_argument('tokens')
    p.add_argument('a')
    p.add_argument('b', nargs='?')
    p.add_argument('--raw', action='store_true')
    p.add_argument('--summary', action='store_true')
    p.add_argument('--qdir')
    p.add_argument('--ref')
    p.add_argument('--out')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--boot', type=int, default=4000)
    p.add_argument('--min-delta', type=float, default=0.005)
    args = p.parse_args()
    if args.summary:
        assert args.qdir and args.ref and not args.b, '--summary needs --qdir and --ref (no B dump)'
        summary_main(args)
    else:
        assert args.b, 'paired mode needs B.kl (or use --summary)'
        paired_main(args)


if __name__ == '__main__':
    main()
