#!/usr/bin/env python3
"""bcq-eval6: score a P4/P5 checkpoint (q_<tag> dir) on eval6 tokens in torch fp32 against a BCQREF1 teacher.

Same math as the teacher (bcq_ref.py), so the KL isolates quantization from p36 runtime numerics.
Writes the p36-perplexity --kl-out format (f32 kl, nll_q, q_tail, i32 flags) for tests/eval6/report.py.

  --parts experts,trunk,head   which quantized pieces replace BF16 (error breakdown)
  --ngram q4                   simulate ple_ngram.bin q4 (per-row absmax/7, f16 scale, as bcq_pack.py)
  --chunk-step N               score chunks 0, N, 2N, ... only (quick controls; not report.py compatible)
  --oracle-router              a BF16 teacher stream runs alongside; every layer's experts get the teacher's top-k
                               ids and weights (upper bound on what router alignment can recover)
  --router routers.pt          replace each listed layer's gate with the q8r entry from a `bcq-quant route`
                               overlay (1E), without re-packing
"""
import argparse
import os
import re
import shutil
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcq_quant as Q  # noqa: E402
import bcq_spinor  # noqa: E402
from bcq_quant import LM, QT, Streams, advance, layer_tensors, log, set_param  # noqa: E402
from bcq_ref import read_tokens  # noqa: E402


def q4_rows(x):
    sc = (x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7).half().float()
    return torch.clamp(torch.round(x / sc), -8, 7) * sc


def apply_q(layer, pk, parts, dev, trunk_q6r=None, L=-1):
    """trunk_q6r: regex; matching trunk tensors are re-quantized from BF16 with q6r RTN (ablation: an upper bound on
    what q6r costs there, since P4 would use GPTQ) instead of their packed codec."""
    tens = layer_tensors(layer)
    cbs = {k: v.to(dev).float() for k, v in pk.items() if k.startswith('cb_') and v is not None}
    for k, p in pk.items():
        if k.startswith('cb_'):
            continue
        if k == 'norms':  # P5-style recovery checkpoints carry the tuned 1-D norm weights alongside
            for n, v in p.items():
                mod = layer.get_submodule(n.rpartition('.')[0])
                set_param(mod, n.rpartition('.')[2], v.to(dev, mod.weight.dtype))
            continue
        if k.startswith('experts.'):
            if 'experts' in parts:
                _, proj, codec, _ = k.split('.')
                v4 = p.get('meta', {}).get('format') == bcq_spinor.FORMAT
                W = bcq_spinor.dequant_spinor_v4_entry(p, dev) if v4 else QT(p, dev, cbs.get(f'cb_{proj}_{codec}'), trainable=False)()
                getattr(layer.mlp.experts, proj + '_proj').data[torch.tensor(p['experts'], device=dev)] = W.to(Q.DT)
        elif 'trunk' in parts:
            m, pname, orig = tens[k]
            if trunk_q6r and re.search(trunk_q6r, k):
                W = Q.quant_tensor(orig.detach().to(Q.DT)[None].reshape(1, -1, orig.shape[-1]), 'q6r', False, L)[0][0]
            else:
                W = QT(p, dev, trainable=False)()[0]
            set_param(m, pname, W.reshape(orig.shape).to(orig.dtype))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--tokens', required=True)
    p.add_argument('--ref', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--qdir', default=None, help='q_<tag> dir; omit for the unquantized control')
    p.add_argument('--parts', default='experts,trunk,head')
    p.add_argument('--ngram', choices=('bf16', 'q4'), default='bf16')
    p.add_argument('--chunk-step', type=int, default=1)
    p.add_argument('--ck', default=None)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--oracle-router', action='store_true')
    p.add_argument('--trunk-q6r', default=None, help='regex of trunk tensors to re-quantize as q6r RTN (ablation)')
    p.add_argument('--head-q6r', action='store_true', help='lm_head as q6r RTN instead of the packed q8r (ablation)')
    p.add_argument('--router', default=None, help='routers.pt overlay from bcq-quant route (1E router alignment)')
    p.add_argument('--norms', default=None, help='norms.pt overlay {layer: {param: tensor}} from tests/step14/roco_norm.py')
    a = p.parse_args()
    parts = set(a.parts.split(',')) if a.qdir else set()

    if a.ngram == 'q4':
        orig = Q.MmapEmbedding.forward
        Q.MmapEmbedding.forward = lambda self, ids: q4_rows(orig(self, ids).float()).to(Q.DT)

    router = torch.load(a.router, map_location='cpu') if a.router else {}
    norms = torch.load(a.norms, map_location='cpu') if a.norms else {}
    all_ids, ctx, first = read_tokens(a.tokens)
    chunks = list(range(0, all_ids.shape[0], a.chunk_step))
    ids = all_ids[chunks]
    lm = LM(a.src)
    ck = a.ck or a.out + '.ck'
    S = Streams(ck, lm, {'e': ids}, {'e': 'e', 't': 'e'} if a.oracle_router else {'e': 'e'})
    with torch.no_grad():
        for L in range(S.next, lm.n_layers):
            t0 = time.time()
            layer = lm.load_layer(L)
            if a.oracle_router:  # teacher pass first (BF16 layer): keep its routing per batch
                ex, route = layer.mlp.experts, []
                orig = ex.forward

                def cap(h, ti, tw):
                    route.append((ti, tw))
                    return orig(h, ti, tw)
                ex.forward = cap
                advance(lm, layer, S, 't', ids, a.bs)
            if parts - {'head'}:
                apply_q(layer, torch.load(f'{a.qdir}/layer{L:02d}.pt', map_location='cpu'), parts, lm.dev, a.trunk_q6r, L)
            if L in router:  # 1E: the refitted q8r router replaces the packed one
                m, pname, orig = layer_tensors(layer)['mlp.gate.weight']
                set_param(m, pname, QT(router[L], lm.dev, trainable=False)()[0].reshape(orig.shape).to(orig.dtype))
            if L in norms:  # Step 1.4 RoCo: RMSNorm-only finetune overlay
                for n, v in norms[L].items():
                    mod = layer.get_submodule(n.rpartition('.')[0])
                    set_param(mod, n.rpartition('.')[2], v.to(lm.dev, mod.weight.dtype))
            if a.oracle_router:  # same batches in the same order: batch k gets the teacher's routing of batch k
                it = iter(route)
                ex.forward = lambda h, ti, tw: orig(h, *next(it))
            advance(lm, layer, S, 'e', ids, a.bs)
            if a.oracle_router:
                ex.__dict__.pop('forward', None)
                del route
            lm.unload_layer(L)
            S.save(L + 1)
            log(f'eval6 layer {L}: {time.time() - t0:.0f}s')
        if 'head' in parts:
            hp = torch.load(f'{a.qdir}/head.pt', map_location='cpu')['lm_head']
            if a.head_q6r:  # RTN q6r of the BF16 head, on the CPU like q8_head
                hp = Q.quant_tensor(lm.get('lm_head.weight', 'cpu').to(Q.DT)[None], 'q6r', False, -1)[1]
            # on the CPU: codes.long() of the 248K x 2048 head is 3.8 GiB (q8_head quantizes on the CPU too)
            lm.lm_head = QT(hp, 'cpu', trainable=False)()[0].to(lm.dev, Q.DT)

        with open(a.ref, 'rb') as f:
            assert f.read(8) == b'BCQREF1\0', 'bad ref magic'
            K, V, N = struct.unpack('<3i', f.read(12))
        per = ctx - first
        assert N == all_ids.shape[0] * per, f'ref has {N} records, tokens need {all_ids.shape[0] * per}'
        rs = 8 * K + 4
        ref = np.memmap(a.ref, np.uint8, 'r', 20, (N, rs))
        tot = np.zeros(4)
        with open(a.out + '.tmp', 'wb') as fo:
            for ci, c in enumerate(chunks):
                h = S.h['e'][ci]
                tgt_all = ids[ci].to(lm.dev)
                for r0 in range(first - 1, ctx - 1, a.rows):
                    r1 = min(r0 + a.rows, ctx - 1)
                    R = r1 - r0
                    lq = torch.log_softmax(lm.logits(h[:, r0:r1].to(lm.dev))[0], -1)
                    n0 = c * per + (r0 - (first - 1))
                    rec = np.ascontiguousarray(ref[n0:n0 + R])
                    rid = torch.from_numpy(rec[:, :4 * K].copy().view(np.int32)).to(lm.dev).long()
                    lp = torch.from_numpy(rec[:, 4 * K:8 * K].copy().view(np.float32)).to(lm.dev).double()
                    pr = lp.exp()
                    lqi = lq.gather(1, rid).double()
                    pt = 1 - pr.sum(1)
                    qt = (1 - lqi.exp().sum(1)).clamp_min(1e-30)
                    kl = (pr * (lp - lqi)).sum(1) + torch.where(pt > 1e-12, pt * torch.log(pt.clamp_min(1e-300) / qt),
                                                                torch.zeros_like(pt))
                    nll = -lq.gather(1, tgt_all[r0 + 1:r1 + 1, None])[:, 0]
                    s5 = lq.topk(5, 1).indices
                    fl = ((s5[:, 0] == rid[:, 0]).int() | ((s5 == rid[:, :1]).any(1).int() << 1)
                          | ((rid[:, :5] == s5[:, :1]).any(1).int() << 2))
                    out = np.zeros((R, 4), np.float32)
                    out[:, 0], out[:, 1], out[:, 2] = kl.float().cpu().numpy(), nll.float().cpu().numpy(), qt.float().cpu().numpy()
                    out[:, 3] = fl.cpu().numpy().astype(np.int32).view(np.float32)
                    fo.write(out.tobytes())
                    tot += [kl.sum().item(), (fl & 1).sum().item(), ((fl >> 1) & 1).sum().item(), R]
        os.replace(a.out + '.tmp', a.out)
    shutil.rmtree(ck, ignore_errors=True)
    log(f'eval6 {a.qdir or "control"} router={len(router) or "none"} parts={sorted(parts)} ngram={a.ngram} chunks={len(chunks)}: '
        f'KL {tot[0] / tot[3]:.5f} top1 {100 * tot[1] / tot[3]:.2f}% top5 {100 * tot[2] / tot[3]:.2f}%')


if __name__ == '__main__':
    main()
