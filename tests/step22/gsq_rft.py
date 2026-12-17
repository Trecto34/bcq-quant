#!/usr/bin/env python3
"""Step 2.2: memory-safe RFT + BARQ + GSQ-style joint grid-assignment / u8 scale recovery.

Per layer on cal21.pt: the BF16 teacher layer produces the target output for every row, then the packed P4
layer is installed (trunk/attention/shared-expert precision frozen, exactly as cmd_polish), and only the
expert-side low-bit parameters are trained:

  * codebook entries (pv2/pv25/pv3) and nf4b levels   -- STE: hard codes in forward, gradients to the entries
  * u8 scale offsets theta = log(s / s0)              -- the scale grid itself

GSQ-style joint grid assignment (--reassign-every K): every K steps, each code slot is re-assigned to the
nearest codebook entry under a gradient-informed target  t = v - lr * g / |g| * std(v)  (a proximal step on
the code grid; the hard codes are written back to the checkpoint).
BARQ balancing (--barq): per-codebook usage is tracked; dead entries are re-seeded by splitting the
best-populated entry (mean +/- std of its assigned vectors), and usage entropy is logged.

A layer is KEPT only when the held-out val rel-MSE on cal21.pt drops, else every tensor is rolled back to
the exact P4 values. Trunk/attention/shared experts are never trained; the packed format is unchanged.

  python tests/step22/gsq_rft.py --qdir alloc_v4a_cal4a_u8-step11b --corpus ~/bcq/work-cal4a/cal21.pt \
      --tag step22smoke --layers 18:20 --steps 40 --bs-train 1 --seq 512 --rows 16 --val-rows 4
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import bcq_codecs as C  # noqa: E402
from bcq_quant import LM, QT, Bg, _lookup, layer_tensors, log, set_param, vram_ok  # noqa: E402


class SmiPeak:
    """Poll nvidia-smi in the background and keep the highest used VRAM (MiB)."""

    def __init__(self, period=0.5):
        self.period, self.peak, self._stop = period, 0, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=5).stdout.split()
                self.peak = max(self.peak, int(o[0]))
            except Exception:
                pass
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        self.t.join(timeout=5)
        return self.peak


def _evict(bg, lm):
    """Drop every finished layer's CUDA tensors (bg reference + allocator cache) before loading the next."""
    gc.collect()
    bg.flush()
    torch.cuda.empty_cache()
    if torch.cuda.memory_allocated() > 2 ** 20:
        log(f'  evict: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB still allocated after flush')
        _log_cuda_live('after evict')


def _log_cuda_live(where):
    """Largest live CUDA tensors at a boundary (diagnostic for the OOM at install_layer)."""
    alive = []
    for o in gc.get_objects():
        try:
            if torch.is_tensor(o) and o.is_cuda:
                alive.append(((o.numel() * o.element_size(), tuple(o.shape), str(o.dtype)), o))
        except Exception:
            continue
    alive.sort(key=lambda x: -x[0][0])
    tot = torch.cuda.memory_allocated() / 2 ** 30
    log(f'  cuda boundary {where}: {tot:.2f} GiB allocated, {len(alive)} live tensors; largest:')
    for (nb, sh, dt), _ in alive[:8]:
        log(f'    {nb / 2 ** 20:8.1f} MiB {str(sh):28s} {dt}')
    if alive:   # who keeps the largest tensor alive
        t = alive[0][1]
        refs = gc.get_referrers(t)
        for rf in refs[:6]:
            what = type(rf).__name__
            extra = ''
            if isinstance(rf, dict):
                ks = [k for k, v in rf.items() if v is t][:3]
                extra = f' keys={ks} len={len(rf)}'
            elif isinstance(rf, (list, tuple)):
                extra = f' len={len(rf)}'
            log(f'      held by {what}{extra}')


def decode(q, idx=None, fp16_round=False, hk=None):
    """QT.forward, but returning the pre-scale values so the grid assignment can hook them."""
    codes = (q.codes if idx is None else q.codes[idx:idx + 1]).long()
    s = (q.s0 * q.theta.exp()) if idx is None else (q.s0[idx:idx + 1] * q.theta[idx:idx + 1].exp())
    if fp16_round:
        s = s.half().float()
    sk = s[..., q.grp]
    if q.codec in C.PV_K:
        cb = q.cb.half().float() if fp16_round else q.cb
        v = _lookup(cb, codes).flatten(-2)
    elif q.codec == 'nf4b':
        lv = q.lv.half().float() if fp16_round else q.lv
        v = _lookup(lv, codes)
    else:
        v = (codes - 32).float() if q.codec == 'q6r' else (codes - 128).float()
    if hk is not None and v.requires_grad:   # record the pre-scale values and their gradient (GSQ grid step)
        vhold, ghold, key = hk
        vhold[key] = v.detach()
        v.register_hook(lambda g, key=key, ghold=ghold: ghold.__setitem__(key, g.detach()))
    W = v * sk
    return C.unrot(W, q.sg) if q.rotate else W


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work-cal4a'))
    p.add_argument('--qdir', required=True, help='P4 q_<qdir> suffix under --work')
    p.add_argument('--corpus', required=True, help='.pt from tests/step21/make_cal21.py {rows, meta}')
    p.add_argument('--tag', default='step22gsq')
    p.add_argument('--layers', default=None, help='A:B layer range (smoke); default all layers')
    p.add_argument('--seq', type=int, default=512, help='prefix length trained per row (causal)')
    p.add_argument('--rows', type=int, default=108, help='max train rows')
    p.add_argument('--val-rows', type=int, default=16)
    p.add_argument('--bs', type=int, default=2, help='batch rows for the no-grad passes')
    p.add_argument('--bs-train', type=int, default=1)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-3, help='scale (theta) learning rate')
    p.add_argument('--lr-cb', type=float, default=3e-4, help='codebook / level learning rate')
    p.add_argument('--anchor', type=float, default=1e-3)
    p.add_argument('--barq', type=int, default=1, help='BARQ dead-code re-seeding (1 = on)')
    p.add_argument('--reassign-every', type=int, default=0, help='GSQ grid re-assignment period in steps (0 = off)')
    p.add_argument('--reassign-lr', type=float, default=0.25, help='proximal step of the grid assignment, in std(v) units')
    p.add_argument('--no-norms', action='store_true', help='freeze the 1-D norm weights (default: train at lr*0.1)')
    p.add_argument('--out', default=None, help='json with the per-layer metrics (default qdir_tag/gsq.json)')
    p.add_argument('--skip-eval', action='store_true')
    p.add_argument('--resume', type=int, default=1, help='skip layers already recorded in the json')
    p.add_argument('--boundary-report', action='store_true', help='log live CUDA tensors before/after install_layer')
    a = p.parse_args()

    corp = torch.load(a.corpus)
    rows_all, meta = corp['rows'], corp.get('meta', {})
    N = rows_all.shape[0]
    n_train = int(meta.get('n_train') or round(N * (1 - meta.get('val_frac', 0.125))))
    T = min(a.seq, rows_all.shape[1])
    ids = {i: rows_all[i:i + 1, :T].clone() for i in range(N)}
    tr_rows = list(range(min(n_train, a.rows)))
    va_rows = list(range(n_train, min(N, n_train + a.val_rows)))
    qdir = f'{a.work}/q_{a.qdir}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    jpath = a.out or f'{outdir}/gsq.json'
    lm = LM(a.src)
    dev = lm.dev
    lo, hi = (int(x) for x in a.layers.split(':')) if a.layers else (0, lm.n_layers)
    lo, hi = max(0, lo), min(hi, lm.n_layers)
    boundary_report = a.boundary_report
    log(f'GSQ: rows train {len(tr_rows)} val {len(va_rows)} seq {T}; layers {lo}:{hi}; qdir {qdir}')

    # residual streams in RAM (bf16): student (running quantized layers) and teacher (BF16 layers)
    with torch.no_grad():
        st = [lm.embed_ids(ids[i]).cpu() for i in range(N)]
        te = [t.clone() for t in st]
    results = json.load(open(jpath))['layers'] if (a.resume and os.path.exists(jpath)) else []
    done_layers = {d['layer'] for d in results}
    bg = Bg()
    for L in range(lo, hi):
        if L in done_layers:
            log(f'GSQ layer {L}: already done, skipping (resume)')
            continue
        t0 = time.time()
        if boundary_report:
            _log_cuda_live(f'before install_layer L{L}')
        _evict(bg, lm)
        torch.cuda.reset_peak_memory_stats()
        smi = SmiPeak()
        pk = bg.load(lambda L=L: torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu')).result()
        layer = lm.load_layer(L)   # no prefetch: the previous layer is already evicted and the cache emptied
        if boundary_report:
            tot = torch.cuda.memory_allocated() / 2 ** 30
            log(f'  boundary L{L}: after install_layer {tot:.2f} GiB allocated')
            boundary_report = False
        # ---- BF16 teacher output for every row (advances the teacher stream) ----
        with torch.no_grad():
            tgt = []
            for b in range(0, N, a.bs):
                sel = range(b, min(N, b + a.bs))
                y = lm.run_layer(layer, torch.cat([te[i].to(dev) for i in sel]), torch.cat([ids[i].to(dev) for i in sel]))
                tgt += list(y.cpu().split(1, 0))
            te = tgt
        for proj in ('gate_up_proj', 'down_proj'):  # experts run from QT below; free the fp32 originals
            layer.mlp.experts._parameters[proj] = None
        torch.cuda.empty_cache()
        tens = layer_tensors(layer)
        cbs, cb_names = {}, []
        for k, v in pk.items():
            if k.startswith('cb_') and v is not None:
                cbs[k] = nn.Parameter(v.to(dev).float())
                cb_names.append(k)
        trunk = {}
        for name, v in pk.items():
            if name.startswith(('cb_', 'experts.')):
                continue
            m, pname, orig = tens[name]
            with torch.no_grad():   # trunk / attention / shared experts: frozen at P4 precision
                set_param(m, pname, QT(v, dev, trainable=False)()[0].reshape(orig.shape).to(orig.dtype))
            trunk[name] = True
        emap = {'gate_up': {}, 'down': {}}
        mods, mods_pk = {}, {}
        for k, v in pk.items():
            if not k.startswith('experts.'):
                continue
            _, proj, codec, _ = k.split('.')
            q = QT(v, dev, cbs.get(f'cb_{proj}_{codec}'), trainable=True)
            mods[k] = q
            mods_pk[k] = v
            for r, e in enumerate(v['experts']):
                emap[proj][e] = (q, r)
        norms = [q for n, q in layer.named_parameters() if q.dim() == 1 and 'norm' in n]
        orig_norms = [q.detach().clone() for q in norms]
        for q in norms:
            q.requires_grad_(not a.no_norms)
        params_cb = [cbs[k] for k in cb_names]
        params_th = [q.theta for q in mods.values()]
        params_lv = [q.lv for q in mods.values() if hasattr(q, 'lv')]
        groups = [{'params': params_th, 'lr': a.lr}, {'params': params_lv, 'lr': a.lr_cb}]
        if params_cb:
            groups.append({'params': params_cb, 'lr': a.lr_cb})
        if not a.no_norms:
            groups.append({'params': norms, 'lr': a.lr * 0.1})
        opt = torch.optim.Adam(groups)
        all_params = [q for g in opt.param_groups for q in g['params']]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.steps), eta_min=a.lr * 0.05)
        ex = layer.mlp.experts
        fp16_eval = [False]
        vhold, ghold = {}, {}

        def hook(key):
            return (vhold, ghold, key)

        def fwd(hidden, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden)
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
            tok_all, kp_all = order // top_k_index.shape[1], order % top_k_index.shape[1]
            st_i, r16 = 0, fp16_eval[0]
            for e, n in enumerate(counts):
                if n == 0:
                    continue
                tok, kp = tok_all[st_i:st_i + n], kp_all[st_i:st_i + n]
                st_i += n
                qg, rg = emap['gate_up'][e]
                qd, rd = emap['down'][e]

                def one(xs, qg=qg, rg=rg, qd=qd, rd=rd, r16=r16):
                    # [0] drops the leading batch dim of the single-expert decode (same as cmd_polish)
                    g, u = F.linear(xs, decode(qg, rg, r16, hook((id(qg), rg)))[0].to(xs.dtype)).chunk(2, dim=-1)
                    return F.linear(ex.act_fn(g) * u, decode(qd, rd, r16, hook((id(qd), rd)))[0].to(xs.dtype))

                y = torch.utils.checkpoint.checkpoint(one, hidden[tok], use_reentrant=False) if torch.is_grad_enabled() else one(hidden[tok])
                out = out.index_add(0, tok, (y * top_k_weights[tok, kp][:, None]).to(out.dtype))
            return out

        ex.forward = fwd
        h_pre = {i: st[i][:, :T].contiguous().pin_memory() for i in range(N)}
        t_pre = {i: te[i][:, :T].contiguous().pin_memory() for i in range(N)}
        id_pre = {i: ids[i][:, :T].contiguous().pin_memory() for i in range(N)}

        def prep(sel):
            return (torch.cat([h_pre[i].to(dev, non_blocking=True) for i in sel]),
                    torch.cat([t_pre[i].to(dev, non_blocking=True) for i in sel]),
                    torch.cat([id_pre[i].to(dev, non_blocking=True) for i in sel]))

        def eval_val(fp16=True):
            fp16_eval[0] = fp16
            num, den = 0.0, 0.0
            with torch.no_grad():
                for b in range(0, len(va_rows), a.bs):
                    sel = va_rows[b:b + a.bs]
                    x, y, ix = prep(sel)
                    o = lm.run_layer(layer, x, ix)
                    num += (o.float() - y.float()).pow(2).sum().item()
                    den += y.float().pow(2).sum().item()
            fp16_eval[0] = False
            return num / max(den, 1e-30)

        def train_step(step):
            """One optimizer step in its own frame, so the autograd graph dies when it returns."""
            sel = [tr_rows[(step * a.bs_train + j) % len(tr_rows)] for j in range(a.bs_train)]
            x, y, ix = prep(sel)
            o = lm.run_layer(layer, x, ix)
            loss = (o.float() - y.float()).pow(2).mean() / y.float().pow(2).mean()
            for k in cb_names:  # anchor the grid to its P4 values
                loss = loss + a.anchor * (cbs[k] - pk[k].to(dev).float()).pow(2).sum() / pk[k].to(dev).float().pow(2).sum()
            for q in mods.values():
                loss = loss + a.anchor * q.theta.pow(2).sum()
            opt.zero_grad(set_to_none=True)
            ghold.clear()
            vhold.clear()
            loss.backward()
            bad = (not math.isfinite(loss.item())) or any(not torch.isfinite(q.grad).all() for q in all_params if q.grad is not None)
            for nm, ps in (('cb', params_cb), ('theta', params_th), ('lv', params_lv)):
                g = math.sqrt(sum(q.grad.pow(2).sum().item() for q in ps if q.grad is not None))
                gnorm[nm] = max(gnorm[nm], g)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()
            return int(bad)

        val_before = eval_val()
        gnorm = {'cb': 0.0, 'theta': 0.0, 'lv': 0.0}
        n_nan = 0
        for step in range(1, a.steps + 1):
            n_nan += train_step(step)
            torch.cuda.empty_cache()
            if a.reassign_every and step % a.reassign_every == 0:
                n_chg = 0
                for q in mods.values():
                    keys = [k for k in ghold if k[0] == id(q)]
                    for k in keys:
                        r = k[1]
                        g = ghold[k]
                        rs = slice(r, r + 1)
                        if q.codec in C.PV_K:
                            cb = q.cb.detach()
                            c_r = q.codes[rs].long()
                            v_r = cb[c_r].flatten(-2)
                            sc = v_r.std().clamp_min(1e-12)
                            gs = g / g.abs().amax().clamp_min(1e-12) * sc
                            t = (v_r - a.reassign_lr * gs).reshape(*v_r.shape[:-1], -1, 2)
                            d = ((t[..., None, :] - cb) ** 2).sum(-1)   # [..., n_pairs, K]
                            new = d.argmin(-1).to(q.codes.dtype)
                        else:
                            lv = q.lv.detach()
                            c_r = q.codes[rs].long()
                            v_r = lv[c_r]
                            sc = v_r.std().clamp_min(1e-12)
                            gs = g / g.abs().amax().clamp_min(1e-12) * sc
                            t = v_r - a.reassign_lr * gs
                            d = (t[..., None] - lv) ** 2       # [1, R, K, len(lv)]
                            new = d.argmin(-1).to(q.codes.dtype)
                        n_chg += (new != c_r).sum().item()
                        q.codes[rs].copy_(new)
                log(f'  GSQ L{L} step {step}: grid assignment changed {n_chg} codes')
            if a.barq and step % 10 == 0:
                barq_log = {}
                for q in mods.values():
                    if q.codec not in C.PV_K:
                        continue
                    keys = [k for k in vhold if k[0] == id(q)]
                    if not keys:
                        continue
                    cnt = torch.bincount(q.codes.flatten().long(), minlength=q.cb.shape[0]).float()
                    p = cnt / cnt.sum().clamp_min(1)
                    ent = -(p * (p + 1e-12).log()).sum().item()
                    dead = (cnt == 0).nonzero().flatten().tolist()
                    if dead:
                        vs = torch.cat([vhold[k].flatten() for k in keys])
                        cs = torch.cat([q.codes[k[1]].flatten() for k in keys])
                        best = cnt.argmax().item()
                        sel_v = vs[cs == best]
                        if len(sel_v) > 1:
                            mu, sd = sel_v.mean(), sel_v.std().clamp_min(1e-6)
                            with torch.no_grad():
                                for j in dead:
                                    q.cb[j] += (mu - q.cb[best]) + sd * torch.randn_like(q.cb[j])
                    e0 = barq_log.setdefault(q.codec, [0, 0.0])
                    e0[0] += len(dead)
                    e0[1] = ent
                log('  BARQ L%d step %d: ' % (L, step) + ' '.join(
                    f'{k} entropy {v[1]:.3f} dead {v[0]}' for k, v in barq_log.items()))
        val_after = eval_val()
        keep = val_after < val_before
        if not keep:  # exact P4 rollback for this layer
            with torch.no_grad():
                for k, q in mods.items():
                    q.theta.zero_()
                    if hasattr(q, 'lv'):
                        q.lv.copy_(q.lv0)
                    q.codes.copy_(mods_pk[k]['codes'])
                for k in cb_names:
                    cbs[k].copy_(pk[k].to(dev).float())
                for q, o in zip(norms, orig_norms):
                    q.copy_(o)
        # freeze with fp16-rounded values, save, then advance the student stream with the final layer
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        smi_peak = smi.stop() / 1024
        with torch.no_grad():
            fp16_eval[0] = True
            newpk = {}
            for k, v in pk.items():
                if k.startswith('cb_'):
                    newpk[k] = v if k not in cbs else cbs[k].detach().half().cpu()
                    continue
                if k not in mods:
                    newpk[k] = v
                    continue
                q = mods[k]
                d = dict(v, scales=(q.s0 * q.theta.exp()).half().cpu(), codes=q.codes.detach().cpu())
                if hasattr(q, 'lv'):
                    d['levels'] = q.lv.detach().half().cpu()
                newpk[k] = d
            newpk['norms'] = {n: p.detach().cpu() for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n}
            st_new = []
            for b in range(0, N, a.bs):
                sel = range(b, min(N, b + a.bs))
                st_new += list(lm.run_layer(layer, torch.cat([st[i].to(dev) for i in sel]),
                                            torch.cat([ids[i].to(dev) for i in sel])).cpu().split(1, 0))
            st = st_new
            fp16_eval[0] = False
            bg.save(f'{outdir}/layer{L:02d}.pt', newpk)
        ex.__dict__.pop('forward', None)   # only after the student stream ran with the final layer
        lm.unload_layer(L)
        # everything that still holds the layer's CUDA tensors must go before the next install
        del layer, h_pre, t_pre, id_pre, mods, mods_pk, cbs, opt, sched, all_params, norms, orig_norms, emap
        # autograd roots of the last step (the graph holds every saved activation) and other per-layer tensors
        ghold.clear()
        vhold.clear()
        for nm in ('x', 'y', 'ix', 'o', 'loss', 'out', 'newpk', 'fwd', 'one', 'hook', 'prep', 'eval_val',
                   'tens', 'trunk', 'ex', 'train_step'):
            locals().pop(nm, None)
        gc.collect()
        torch.cuda.empty_cache()
        d = dict(layer=L, val_before=val_before, val_after=val_after, kept=keep, steps=a.steps, seq=T,
                 rows=len(tr_rows), val_rows=len(va_rows), gnorm=gnorm, nan=n_nan, peak_gib=peak,
                 smi_peak_gib=smi_peak, sec=time.time() - t0, reassign_every=a.reassign_every, barq=bool(a.barq))
        results.append(d)
        json.dump(dict(args=vars(a), layers=results), open(jpath + '.tmp', 'w'), indent=1)
        os.replace(jpath + '.tmp', jpath)
        log(f'GSQ layer {L}: val {val_before:.6f} -> {val_after:.6f} ({"KEEP" if keep else "REVERT"}) '
            f'gnorm cb {gnorm["cb"]:.3e} theta {gnorm["theta"]:.3e} lv {gnorm["lv"]:.3e} nan {n_nan} '
            f'peak {peak:.2f}/{smi_peak:.2f} GiB {time.time() - t0:.0f}s')
    bg.flush()
    bg.close()
    log(f'GSQ {a.tag}: kept {sum(d["kept"] for d in results)}/{len(results)} layers')


if __name__ == '__main__':
    main()
