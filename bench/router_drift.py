#!/usr/bin/env python3
"""Router drift: per-layer top-8 MoE routing agreement between a quantized checkpoint and the BF16 teacher.

Both models run their own residual stream over an eval6 slice, so layer L's numbers include the drift of every
quantized layer before it ("cumulative"). Per layer and token (scored positions, as eval6):
  jaccard   |A & B| / |A | B| of the top-8 expert sets (unweighted: expert #8 counts like expert #1)
  wov       routing-weight overlap sum_e min(w_t(e), w_q(e)) of the normalized top-8 weights (1 = same mixture)
  local_*   the quantized router on the TEACHER's exact MoE input: drift the q8r router itself adds
Each also on assistant positions only (positions whose prediction is an assistant-turn token, as report.py).

  python bench/router_drift.py --tokens work/eval6.tokens.bin --meta eval6/eval6.meta.json \
      --tokenizer eval6/tokenizer.json --qdir work-cal4a/q_alloc_v4b_cal4a-v4 --out eval6/router_drift.json
"""
import argparse, json, os, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from bcq_quant import LM, QT, Streams, advance, layer_tensors, log, set_param  # noqa: E402
from bcq_ref import read_tokens  # noqa: E402
from bcq_eval6 import apply_q  # noqa: E402


def jaccard(a, b):
    """a, b [N, k] expert ids -> [N] |A & B| / |A | B|."""
    inter = (a[:, :, None] == b[:, None, :]).any(-1).sum(-1).float()
    return inter / (2 * a.shape[1] - inter)


def wov(a, wa, b, wb):
    """Routing-weight overlap of two top-k mixtures: sum over shared experts of min(normalized weights). [N]"""
    wa, wb = wa / wa.sum(-1, keepdim=True), wb / wb.sum(-1, keepdim=True)
    m = a[:, :, None] == b[:, None, :]
    return (m * torch.minimum(wa[:, :, None], wb[:, None, :])).sum((1, 2))


def assistant_positions(ids, first, tok_path):
    """[chunks, ctx-first] bool: position q is assistant if token q+1 is inside an assistant turn (report.py rule)."""
    tj = json.load(open(tok_path))
    sp = {t['content']: t['id'] for t in tj['added_tokens']}
    IMS, IME, AS = sp['<|im_start|>'], sp['<|im_end|>'], tj['model']['vocab']['assistant']
    C, ctx = ids.shape
    out = torch.zeros(C, ctx - first, dtype=torch.bool)
    for c in range(C):
        t, on = ids[c].tolist(), -1
        for p in range(1, ctx):
            if t[p - 1] == IMS:
                on = p + 2 if t[p] == AS else -1
            elif on >= 0 and p >= on:
                if p - 1 >= first:
                    out[c, p - 1 - first] = True
                if t[p] == IME:
                    on = -1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--tokens', required=True)
    p.add_argument('--meta', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--qdir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--router', default=None, help='routers.pt overlay from bcq-quant route (Arm A)')
    p.add_argument('--norms', default=None, help='norms.pt overlay from tests/step14/roco_norm.py (Arm B)')
    p.add_argument('--chunk-step', type=int, default=4)
    p.add_argument('--bs', type=int, default=2)
    a = p.parse_args()
    all_ids, ctx, first = read_tokens(a.tokens)
    chunks = list(range(0, all_ids.shape[0], a.chunk_step))
    ids = all_ids[chunks]
    doms = [json.load(open(a.meta))['domains'][c] for c in chunks]
    tok_dom = [d for d in doms for _ in range(ctx - first)]
    asst = assistant_positions(ids, first, a.tokenizer).reshape(-1)
    router = torch.load(a.router, map_location='cpu') if a.router else {}
    norms = torch.load(a.norms, map_location='cpu') if a.norms else {}
    lm = LM(a.src)
    S = Streams(a.out + '.ck', lm, {'e': ids}, {'t': 'e', 'q': 'e'})
    res = json.load(open(a.out)) if os.path.exists(a.out) and S.next else {'layers': []}
    with torch.no_grad():
        for L in range(S.next, lm.n_layers):
            t0 = time.time()
            layer = lm.load_layer(L)
            ex = layer.mlp.experts
            orig = ex.forward
            top = {'t': [], 'q': [], 'h': []}
            sc = lambda x: x.reshape(-1, ctx, x.shape[-1])[:, first:].reshape(-1, x.shape[-1])  # scored positions

            def cap(name):
                def f(h, ti, tw):
                    top[name].append((sc(ti).cpu(), sc(tw).float().cpu()))
                    if name == 't':
                        top['h'].append(sc(h).cpu())
                    return orig(h, ti, tw)
                return f

            ex.forward = cap('t')
            advance(lm, layer, S, 't', ids, a.bs)
            apply_q(layer, torch.load(f'{a.qdir}/layer{L:02d}.pt', map_location='cpu'), {'experts', 'trunk'}, lm.dev)
            if L in router:  # Arm A: the refitted q8r router replaces the packed one
                m, pname, orig_p = layer_tensors(layer)['mlp.gate.weight']
                set_param(m, pname, QT(router[L], lm.dev, trainable=False)()[0].reshape(orig_p.shape).to(orig_p.dtype))
            if L in norms:  # Arm B: RMSNorm-only finetune
                for n, v in norms[L].items():
                    mod = layer.get_submodule(n.rpartition('.')[0])
                    set_param(mod, n.rpartition('.')[2], v.to(lm.dev, mod.weight.dtype))
            # local: the quantized router on the teacher's own MoE input
            loc = [layer.mlp.gate(h.to(lm.dev)) for h in top.pop('h')]
            loc = (torch.cat([x[2].cpu() for x in loc]), torch.cat([x[1].float().cpu() for x in loc]))
            ex.forward = cap('q')
            advance(lm, layer, S, 'q', ids, a.bs)
            ex.__dict__.pop('forward', None)
            ti, tw = (torch.cat(x) for x in zip(*top['t']))
            qi, qw = (torch.cat(x) for x in zip(*top['q']))
            m = {'jaccard': jaccard(ti, qi), 'wov': wov(ti, tw, qi, qw),
                 'local_jaccard': jaccard(ti, loc[0]), 'local_wov': wov(ti, tw, *loc)}
            row = {'layer': L}
            for k, v in m.items():
                row[k] = v.mean().item()
                row[k + '_asst'] = v[asst].mean().item()
            row['by_domain_wov'] = {d: m['wov'][[i for i, x in enumerate(tok_dom) if x == d]].mean().item()
                                    for d in dict.fromkeys(doms)}
            res['layers'].append(row)
            json.dump(res, open(a.out, 'w'), indent=1)
            lm.unload_layer(L)
            S.save(L + 1)
            log(f'router L{L}: jaccard {row["jaccard"]:.4f} (asst {row["jaccard_asst"]:.4f}) wov {row["wov"]:.4f} '
                f'(asst {row["wov_asst"]:.4f}) local jaccard {row["local_jaccard"]:.4f} wov {row["local_wov"]:.4f}, '
                f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
