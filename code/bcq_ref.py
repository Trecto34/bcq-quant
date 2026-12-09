#!/usr/bin/env python3
"""bcq-ref: teacher reference for eval6 (EXL3-comparable eval). Layer-major fp32 teacher, same LM as P1.

Reads a BCQTOK1 tokens file (n_chunks independent sequences of ctx tokens, scored from `first`) and
writes a BCQREF1 file: per scored position p (predicting tokens[p] from tokens[0..p)), the teacher's
top-K log-softmax over the full vocab (ids int32[K], logp f32[K], sorted desc) + logp of tokens[p].

  python3 bcq_ref.py --tokens ~/bcq-eval6/eval6.tokens.bin --out ~/bcq-eval6/eval6.ref.bin
"""
import argparse
import os
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_quant import LM, Streams, advance, log  # noqa: E402


def read_tokens(path):
    with open(path, 'rb') as f:
        assert f.read(8) == b'BCQTOK1\0', 'bad tokens magic'
        n, ctx, first = struct.unpack('<3i', f.read(12))
        t = np.frombuffer(f.read(), np.int32)
    assert t.size == n * ctx, f'tokens size {t.size} != {n}*{ctx}'
    return torch.from_numpy(t.reshape(n, ctx).astype(np.int64)), ctx, first


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--tokens', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ck', default=os.path.expanduser('~/bcq/work/ck_ref_eval6'))
    p.add_argument('--k', type=int, default=1024)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--rows', type=int, default=256, help='logit rows per head matmul')
    a = p.parse_args()

    ids, ctx, first = read_tokens(a.tokens)
    n = ids.shape[0]
    lm = LM(a.src)
    S = Streams(a.ck, lm, {'e': ids}, {'e': 'e'})
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(L)
        with torch.no_grad():
            advance(lm, layer, S, 'e', ids, a.bs)
        lm.unload_layer(L)
        S.save(L + 1)
        log(f'ref layer {L}: {time.time() - t0:.0f}s')

    V = lm.cfg.vocab_size
    tmp = a.out + '.tmp'
    with open(tmp, 'wb') as f, torch.no_grad():
        f.write(b'BCQREF1\0' + struct.pack('<3i', a.k, V, n * (ctx - first)))
        for c in range(n):
            h = S.h['e'][c]                                   # [1, ctx, hc*H]
            tgt = ids[c].to(lm.dev)
            for r0 in range(first - 1, ctx - 1, a.rows):      # logits row r predicts tokens[r+1]
                r1 = min(r0 + a.rows, ctx - 1)
                lp = torch.log_softmax(lm.logits(h[:, r0:r1].to(lm.dev))[0], -1)
                assert lp.shape[-1] == V, f'vocab {lp.shape[-1]} != {V}'
                v, i = lp.topk(a.k, -1)                       # sorted descending
                lt = lp.gather(-1, tgt[r0 + 1:r1 + 1, None])[:, 0]
                rec = np.concatenate([i.int().cpu().numpy().view(np.uint8), v.float().cpu().numpy().view(np.uint8),
                                      lt.float().cpu().numpy()[:, None].view(np.uint8)], 1)
                f.write(rec.tobytes())
            log(f'ref chunk {c + 1}/{n}')
    os.replace(tmp, a.out)
    log(f'wrote {a.out}: {n * (ctx - first)} records, K={a.k}, V={V}')


if __name__ == '__main__':
    main()
