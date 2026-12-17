#!/usr/bin/env python3
"""Step 1.4 Arm B: RoCo (Routing-Consistent RMSNorm Finetune) on the P4 checkpoint, RMSNorm-only.

Per layer: capture the BF16 teacher's MoE input + routing on the router corpus, install the packed P4 checkpoint
(experts/trunk via QT, exactly as bcq_eval6.apply_q), freeze every weight and train ONLY the 1-D RMSNorm weights
with Adam through the layer prefix (the forward is stopped at the router, so no expert activations are kept):

    loss = KL(teacher top-k || student) + w_mse * rel-MSE(MoE input vs teacher) + w_anchor * |w - w0|^2 / |w0|^2

A layer is KEPT only when the held-out weighted top-8 routing overlap improves over the untouched P4 layer, else
the norm weights roll back (the DRQ failure mode is exactly "fits calibration, hurts held-out").
Overlay: <qdir>_<tag>/norms.pt {layer: {param_name: tensor}}.

  python tests/step14/roco_norm.py --qdir ~/bcq/work-cal4a/q_alloc_v4a_cal4a_u8-step11b \
      --corpus ~/bcq/work-cal4a/route_rows.pt --tag step14roco --layers 0:2
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
from bcq_quant import LM, Streams, advance, log  # noqa: E402
from bcq_eval6 import apply_q  # noqa: E402


class _Stop(Exception):
    pass


def topk_pack(logits, k):
    v, i = logits.topk(k, -1)
    lse = torch.logsumexp(logits, -1)
    lt = torch.logsumexp(logits.scatter(1, i, -torch.inf), -1) - lse
    return v.half(), i.short(), lse, lt


def route_kl(logits, t):
    tv, ti, lse, lt = t
    ti = ti.long()
    ls = torch.log_softmax(logits, -1)
    lps = ls.gather(1, ti)
    lpt = tv.float() - lse[:, None]
    lts = torch.logsumexp(logits.scatter(1, ti, -torch.inf), -1) - torch.logsumexp(logits, -1)
    return (lpt.exp() * (lpt - lps)).sum(1) + lt.exp() * (lt - lts)


def routing_metrics(logits, t):
    """Mean top-k KL and normalized top-8 weight overlap vs the teacher pack."""
    kl = route_kl(logits, t).mean().item()
    ps, js = torch.softmax(logits, -1).topk(8, -1)
    pt = (t[1][:, :8].long(), (t[0][:, :8].float() - t[2][:, None]).exp())
    eq = pt[0][:, :, None] == js[:, None, :]
    ws = ps / ps.sum(1, keepdim=True)
    ov = torch.minimum(pt[1] / pt[1].sum(1, keepdim=True), (eq * ws[:, None, :]).sum(2)).sum().item() / len(logits)
    return kl, ov


def norm_params(layer):
    return [(n, p) for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n]


def gate_logits(lm, layer, h, ids, grad=False):
    """Run the layer prefix on h [B, T, hc*H] and return the flattened MoE input and router logits."""
    gate = layer.mlp.gate
    cap = []

    def pre(mod, inp):
        cap.append(inp[0])
        raise _Stop
    hk = gate.register_forward_pre_hook(pre)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    try:
        with ctx:
            lm.run_layer(layer, h, ids)   # same masks/position embeddings as eval6
    except _Stop:
        pass
    hk.remove()
    x = cap[0].reshape(-1, cap[0].shape[-1])
    return x, F.linear(x, gate.weight).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    ap.add_argument('--work', default=os.path.expanduser('~/bcq/work-cal4a'))
    ap.add_argument('--qdir', required=True)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--tag', default='roco')
    ap.add_argument('--layers', default=None)
    ap.add_argument('--val-frac', type=float, default=0.125)
    ap.add_argument('--bs', type=int, default=2)
    ap.add_argument('--topk', type=int, default=8)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--lr', type=float, default=3e-2)
    ap.add_argument('--w-mse', type=float, default=0.1)
    ap.add_argument('--w-anchor', type=float, default=1e-3)
    ap.add_argument('--ov-margin', type=float, default=0.0005)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    corp = torch.load(a.corpus)['rows']
    N, T = corp.shape
    nv = max(1, round(N * a.val_frac))
    ids = {'all': corp}
    qdir = f'{a.work}/q_{a.qdir}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    lm = LM(a.src)
    dev = lm.dev
    g = torch.Generator().manual_seed(a.seed)
    jpath, opath = f'{outdir}/roco.json', f'{outdir}/norms.pt'
    logs = json.load(open(jpath))['layers'] if os.path.exists(jpath) else []
    overlay = torch.load(opath) if os.path.exists(opath) else {}
    lo, hi = (int(x) for x in a.layers.split(':')) if a.layers else (0, lm.n_layers)
    tr = torch.arange((N - nv) * T)
    va = torch.arange((N - nv) * T, N * T)
    for L in range(lo, min(hi, lm.n_layers)):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        layer = lm.load_layer(L)
        # ---- teacher MoE input + routing on the BF16 layer ----
        with torch.no_grad():
            xt, lt = [], []
            for b in range(0, N, a.bs):
                x, lg = gate_logits(lm, layer, lm.embed_ids(corp[b:b + a.bs]).to(dev), corp[b:b + a.bs].to(dev))
                xt.append(x.float().cpu())
                lt.append(lg.cpu())
            Xt = torch.cat(xt)
            TP = topk_pack(torch.cat(lt), a.topk)
            del xt, lt
        # ---- install the packed P4 checkpoint and freeze everything except the norms ----
        apply_q(layer, torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu'), {'experts', 'trunk'}, dev)
        for p in layer.parameters():
            p.requires_grad_(False)
        nm = norm_params(layer)
        w0 = {n: p.detach().clone() for n, p in nm}
        for n, p in nm:
            p.requires_grad_(True)
        opt = torch.optim.Adam([p for _, p in nm], lr=a.lr)

        vid = corp[(N - nv):]

        def metrics():
            """Routing of the quantized stream (norms + packed weights) vs the BF16 teacher's routing."""
            lg, xs = [], []
            with torch.no_grad():
                for b in range(0, nv, a.bs):
                    x, l = gate_logits(lm, layer, lm.embed_ids(vid[b:b + a.bs]).to(dev), vid[b:b + a.bs].to(dev))
                    lg.append(l)
                    xs.append(x.float())
            kl, ov = routing_metrics(torch.cat(lg), tuple(x[va].to(dev) for x in TP))
            return kl, ov, torch.cat(xs)

        kl0, ov0, _ = metrics()
        best = (ov0, {n: v.clone() for n, v in w0.items()}, 0)
        for step in range(1, a.steps + 1):
            b = int(torch.randint(0, N - nv - a.bs, (1,), generator=g).item())
            nrows = min(a.bs, N - nv - b)
            h = lm.embed_ids(corp[b:b + nrows]).to(dev)
            idx = torch.arange(b * T, (b + nrows) * T)
            x, lg = gate_logits(lm, layer, h, corp[b:b + nrows].to(dev), grad=True)
            loss = route_kl(lg, tuple(t[idx].to(dev) for t in TP)).mean()
            loss = loss + a.w_mse * (x.float() - Xt[idx].to(dev)).pow(2).sum() / Xt[idx].to(dev).pow(2).sum()
            for n, p in nm:
                loss = loss + a.w_anchor * (p - w0[n]).pow(2).sum() / w0[n].pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 10 == 0 or step == a.steps:   # keep the best HELD-OUT state, not the last one
                kl, ov, _ = metrics()
                if ov > best[0]:
                    best = (ov, {n: p.detach().clone() for n, p in nm}, step)
                log(f'  RoCo L{L} step {step}: loss {loss.item():.6f} val ov {ov:.4f} kl {kl:.5f} (best {best[0]:.4f} @{best[2]})')
        for n, p in nm:                            # always restore the best held-out state
            with torch.no_grad():
                p.copy_(best[1][n])
        kl1, ov1, _ = metrics()
        keep = ov1 > ov0 + a.ov_margin
        if keep:
            overlay[L] = {n: p.detach().cpu() for n, p in nm}
        logs.append(dict(layer=L, kl_before=kl0, ov_before=ov0, kl_after=kl1, ov_after=ov1, kept=keep,
                         steps=a.steps, lr=a.lr, sec=time.time() - t0,
                         peak_gib=torch.cuda.max_memory_allocated() / 2**30))
        torch.save(overlay, opath + '.tmp')
        os.replace(opath + '.tmp', opath)
        json.dump(dict(args=vars(a), layers=logs), open(jpath + '.tmp', 'w'), indent=1)
        os.replace(jpath + '.tmp', jpath)
        lm.unload_layer(L)
        del layer
        torch.cuda.empty_cache()
        d = logs[-1]
        log(f'RoCo layer {L}: ov {d["ov_before"]:.4f} -> {d["ov_after"]:.4f}, KLtop8 {d["kl_before"]:.5f} -> '
            f'{d["kl_after"]:.5f}, {"KEEP" if keep else "ROLLBACK"}, {d["sec"]:.0f}s, peak {d["peak_gib"]:.1f} GiB')
    log(f'RoCo {a.tag}: kept {sum(d["kept"] for d in logs)}/{len(logs)} layers')


if __name__ == '__main__':
    main()
