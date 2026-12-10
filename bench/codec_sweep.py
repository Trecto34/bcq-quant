#!/usr/bin/env python3
"""v4 codec sweep: held-out GPTQ output error of pv2 / pv25 / pv3 / nf4b on real routed experts.

Teacher streams up to layer L (corpus.pt calib for Hessians, eval rows held out). At L in --layers,
for --n experts spread over routing frequency (hot..cold), GPTQ each projection with each codec
exactly as P4 does it (WHT-32 rotation, gauss codebooks, cold-expert prior, adaptive damping), then
  err = sum_e ||(W_e - Q_e) X_e^T||^2 / sum_e ||W_e X_e^T||^2     (X_e = held-out eval inputs of e)
i.e. the token-weighted relative output error. Also printed: err ratio vs pv2 (the alloc RATIO table).

  .venv/bin/python bench/codec_sweep.py [--layers 0 3] [--n 32]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import bcq_codecs as C  # noqa: E402
from bcq_quant import LM, Streams, advance, codebooks_for, log, patch_experts, quant_tensor  # noqa: E402

CODECS = ('pv2', 'pv25', 'pv3', 'nf4b')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work'))
    p.add_argument('--layers', type=int, nargs='+', default=[0, 3])
    p.add_argument('--n', type=int, default=32, help='experts sampled per layer')
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--prior', type=float, default=256)
    a = p.parse_args()

    corp = torch.load(f'{a.work}/corpus.pt')
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    lm = LM(a.src)
    S = Streams(f'{a.work}/ck_codec_sweep', lm, ids, {'calib': 'calib', 'eval': 'eval'})
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    res = {}
    for L in range(max(a.layers) + 1):
        layer = lm.load_layer(L)
        if L not in a.layers:
            with torch.no_grad():
                advance(lm, layer, S, 'calib', ids['calib'], a.bs)
                advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
            lm.unload_layer(L)
            log(f'layer {L} advanced')
            continue
        t0 = time.time()
        ex = layer.mlp.experts
        # pass 1: routing counts on calib (pick experts across the frequency range)
        cnt = torch.zeros(E)

        def count_cb(e, x, act, w, tok=None):
            cnt[e] += len(w)
        un = patch_experts(layer, count_cb)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs, keep=False)
        order = torch.argsort(cnt, descending=True)
        alive = order[cnt[order] > 0]
        sel = alive[torch.linspace(0, len(alive) - 1, a.n).round().long()].tolist()
        pos = {e: i for i, e in enumerate(sel)}
        # pass 2: Hessians of the sampled experts on calib
        Hgu = torch.zeros(len(sel), Hd, Hd, device=lm.dev)
        Hdn = torch.zeros(len(sel), I, I, device=lm.dev)

        def h_cb(e, x, act, w, tok=None):
            if e in pos:
                i = pos[e]
                Hgu[i] += x.float().T @ x.float()
                Hdn[i] += act.float().T @ act.float()
        un()
        un = patch_experts(layer, h_cb)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs, keep=False)
        # pass 3: held-out inputs of the sampled experts on eval
        Xe = {e: ([], []) for e in sel}

        def x_cb(e, x, act, w, tok=None):
            if e in pos:
                Xe[e][0].append(x.float().cpu())
                Xe[e][1].append(act.float().cpu())
        un()
        un = patch_experts(layer, x_cb)
        with torch.no_grad():
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2, keep=False)
        un()
        # P4's cold-expert prior and adaptive damping
        n = cnt[sel].to(lm.dev)
        wp = (a.prior - n).clamp_min(0)[:, None, None]
        Hgu += wp * (Hgu.sum(0) / n.sum().clamp_min(1))
        Hdn += wp * (torch.diagonal(Hdn, dim1=-2, dim2=-1).sum() / (I * n.sum().clamp_min(1))) * torch.eye(I, device=lm.dev)
        n_eval = {e: sum(len(t) for t in Xe[e][0]) for e in sel}
        out = {'experts': sel, 'calib_tokens': cnt[sel].int().tolist(), 'eval_tokens': [n_eval[e] for e in sel]}
        for proj, Hx, xi in (('gate_up', Hgu, 0), ('down', Hdn, 1)):
            W3 = getattr(ex, proj + '_proj')[torch.tensor(sel, device=lm.dev)]
            K = W3.shape[-1]
            damp = (0.08 + 2.0 * K / (n + K)).clamp(0.08, 1.0)
            for codec in CODECS:
                cb = codebooks_for(W3, codec, True, lm.dev)
                with torch.no_grad():
                    Q, _ = quant_tensor(W3, codec, True, L, H=Hx, cb=cb, damp=damp)
                num = den = 0.0
                per = []
                for i, e in enumerate(sel):
                    if not Xe[e][xi]:
                        per.append(None)
                        continue
                    X = torch.cat(Xe[e][xi]).to(lm.dev)
                    W = W3[i].float()
                    y, dy = X @ W.T, X @ (W - Q[i].float()).T
                    num += dy.pow(2).sum().item()
                    den += y.pow(2).sum().item()
                    per.append(dy.pow(2).sum().item() / max(y.pow(2).sum().item(), 1e-30))
                out[f'{proj}.{codec}'] = {'err': num / den, 'per_expert': per}
                log(f'L{L} {proj} {codec} ({C.BITS[codec]} bpw): held-out rel err {num / den:.5f}')
        res[L] = out
        del Hgu, Hdn
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        lm.unload_layer(L)
        log(f'layer {L} swept in {time.time() - t0:.0f}s')
    json.dump(res, open(f'{a.work}/codec_sweep.json', 'w'), indent=1)
    print('\nheld-out rel output err (token-weighted); ratio vs pv2 in ()')
    for proj in ('gate_up', 'down'):
        for L, r in res.items():
            base = r[f'{proj}.pv2']['err']
            print(f'L{L} {proj:8}' + ''.join(f'  {c} {r[f"{proj}.{c}"]["err"]:.5f} ({r[f"{proj}.{c}"]["err"] / base:.3f})' for c in CODECS))


if __name__ == '__main__':
    main()
