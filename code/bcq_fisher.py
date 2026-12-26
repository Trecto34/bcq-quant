#!/usr/bin/env python3
"""1-backward-pass diagonal H_out empirical Fisher collector for bcq-quant.

Engineered for an RTX 3080 10 GB + 32 GB RAM:
  - Only ONE decoder layer lives on GPU at a time (parameter grads disabled: requires_grad=False).
  - Forward pass runs under torch.no_grad() to stream residual inputs h_in[L] (in RAM or spilled
    to disk when total bytes exceed --max-ram-gib, deleted immediately as backward consumes them).
  - Head pass chunks cross-entropy over sequence tokens (--tchunk 256) so Qwen4's 248k-vocab
    lm_head never allocates a full [T, V] backward tensor, then frees lm_head before layers run.
  - Reverse pass (L = n_layers - 1 .. 0) enables grad on ONE layer at a time (with optional
    sub-module gradient checkpointing), attaches backward hooks to expert linear outputs
    y_gu = W_gu[e] @ x and y_dn = W_dn[e] @ a, accumulates exact diagonal empirical Fisher
        g2_gu[e, r] = sum_{t in e} (dL / dy_gu[t, r])^2
        g2_dn[e, r] = sum_{t in e} (dL / dy_dn[t, r])^2
    and computes exact total & per-hit diagonal Fisher importance scores WITHOUT double-counting
    routing frequency (cnt) or routing weight (w_e):
        row_e[e, r]   = sum_k W[e, r, k]^2 * E[x_k^2 | e]          (cnt-free conditional energy)
        F_tot[e]      = (1 / N_tok) * sum_r g2[e, r] * row_e[e, r] (exact: contains cnt & w^2!)
        F_cond[e]     = sum_r (g2[e, r] / max(cnt[e], 1)) * row_e[e, r]
    When P3 cmd_alloc uses pooled routing (no --lam), it consumes F_tot directly (NO mass factor).
    When P3 uses domain-max routing (--lam), it consumes mass * (F_cond / E[w^2 | e]).

CLI example (Qwen4-35B-A3B on RTX 3080 10 GB):
  python code/bcq_fisher.py --src ~/bcq/src --work ~/bcq/work \\
      --out ~/bcq/work/fisher_hout.pt --rows 16 --bs 1 --tchunk 256 --checkpoint
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def _log(*args: Any) -> None:
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def shrink_fisher_eb(s_raw: torch.Tensor, hits: torch.Tensor, k0: float = 0.0) -> torch.Tensor:
    """FITQ-style Empirical-Bayes shrinkage of per-expert conditional Fisher scores toward the layer mean.

    s_eb[e] = (hits[e] * max(s_raw[e], 0) + k0 * mu_active) / (hits[e] + k0)
    With k0 <= 0 returns max(s_raw, 0) unchanged.
    """
    s = s_raw.double().clamp_min(0.0)
    h = hits.double().clamp_min(0.0)
    k0_f = max(0.0, float(k0))
    if k0_f <= 0.0:
        return s
    active = h > 0.0
    if not active.any():
        return torch.zeros_like(s)
    mu = s[active].mean()
    return (h * s + k0_f * mu) / (h + k0_f).clamp_min(1e-30)


def compute_expert_fisher_scores(
    g2: torch.Tensor,
    ex2: torch.Tensor,
    W: torch.Tensor,
    cnt: torch.Tensor,
    w2_sum: torch.Tensor,
    n_tok: int,
    eb_k0: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute exact total, conditional, and routing-free diagonal Fisher scores for one projection.

    Args:
        g2: [E, R] summed output-gradient squares sum_{t in e} (dL/dy_t)^2 (already includes cnt & w^2).
        ex2: [E, K] conditional mean input squares E[x_k^2 | e] (cnt-free).
        W: [E, R, K] weight tensor (same projection as g2/ex2).
        cnt: [E] number of routed token hits per expert.
        w2_sum: [E] sum_{t in e} w_{t,e}^2 of squared routing weights per expert.
        n_tok: total number of scored next-token positions across the calibration set.
        eb_k0: optional Empirical-Bayes shrinkage pseudo-count for F_cond (0.0 = exact, no shrinkage).

    Returns dict of float64 [E] tensors:
        row_imp:   sum_r (sum_k W[e,r,k]^2 * E[x_k^2 | e])   (matches P1 imp_gu / imp_dn)
        F_tot:     (1 / n_tok) * sum_r g2[e,r] * row_e[e,r]  (contains cnt & w^2; DO NOT mult by mass!)
        F_cond:    sum_r (g2[e,r]/cnt[e]) * row_e[e,r]       (per-hit; invariant to cnt, contains w^2)
        sens_unw:  F_cond / E[w^2 | e]                       (invariant to cnt AND routing weight scale)
        g2_eff:    F_cond / row_imp                          (row-energy-weighted mean E[(dL/dy)^2 | e])
    """
    g2d = g2.double()
    ex2d = ex2.double()
    W_det = W.detach()
    cnt_d = cnt.double()
    cnt_safe = cnt_d.clamp_min(1.0)
    w2_d = w2_sum.double()
    denom_tok = max(int(n_tok), 1)

    # row_e[e, r] = sum_k W[e, r, k]^2 * E[x_k^2 | e], chunked over experts to avoid multi-GiB FP64 temps
    E, R = W_det.shape[0], W_det.shape[1]
    row_e = torch.empty((E, R), device=g2d.device, dtype=torch.float64)
    for e0 in range(0, E, 16):
        e1 = min(E, e0 + 16)
        wc = W_det[e0:e1].to(device=g2d.device, dtype=torch.float64)
        row_e[e0:e1] = torch.einsum('ek,erk->er', ex2d[e0:e1], wc * wc)
    row_imp = row_e.sum(dim=-1)

    # Total exact diagonal Fisher score: contains routing count n_e and squared routing weight w^2.
    F_tot = (g2d * row_e).sum(dim=-1) / float(denom_tok)

    # Per-hit conditional Fisher score: cancels routing count n_e.
    g2_mean = g2d / cnt_safe[:, None]
    F_cond_raw = (g2_mean * row_e).sum(dim=-1)
    F_cond = shrink_fisher_eb(F_cond_raw, cnt_d, k0=eb_k0) if eb_k0 > 0.0 else F_cond_raw

    # Routing-weight-stripped conditional sensitivity (safe to multiply by P3 domain-max `mass`).
    w2_mean = (w2_d / cnt_safe).clamp_min(1e-30)
    sens_unw = torch.where(cnt_d > 0.0, F_cond / w2_mean, torch.zeros_like(F_cond))

    # Row-energy-weighted effective diagonal H_out per hit.
    g2_eff = torch.where(row_imp > 1e-30, F_cond / row_imp.clamp_min(1e-30), torch.zeros_like(F_cond))

    return {
        'row_imp': row_imp,
        'F_tot': F_tot,
        'F_cond': F_cond,
        'sens_unw': sens_unw,
        'g2_eff': g2_eff,
    }


def patch_experts_fisher(layer: nn.Module, st: dict[str, torch.Tensor]) -> Callable[[], None]:
    """Patch layer.mlp.experts.forward to accumulate exact diagonal H_out (dL/dy)^2 on backward.

    Uses out-of-place index_add (safe under torch.autograd.grad and gradient checkpointing).
    Attaches backward hooks and accumulates forward moments ONLY when y_gu.requires_grad is True,
    so checkpointing's no_grad forward pass never double-counts hits or activations.
    """
    ex = layer.mlp.experts

    def fwd(hidden: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = hidden.new_zeros(hidden.shape)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
        tok_all = order // top_k_index.shape[1]
        kpos_all = order % top_k_index.shape[1]
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            tok, kp = tok_all[start:start + n], kpos_all[start:start + n]
            start += n
            x = hidden[tok]
            y_gu = F.linear(x, ex.gate_up_proj[e])
            g, u = y_gu.chunk(2, dim=-1)
            a = ex.act_fn(g) * u
            w = top_k_weights[tok, kp]
            y_dn = F.linear(a, ex.down_proj[e])
            if y_gu.requires_grad:
                # Accumulate forward moments inside the backward hooks (not during forward)
                # so non-reentrant gradient checkpointing never double-counts them on recompute.
                with torch.no_grad():
                    wf = w.detach().double()
                    n_val = float(n)
                    w_sum = wf.sum()
                    w2_s = wf.pow(2).sum()
                    x_sq = x.detach().double().pow(2).sum(0)
                    a_sq = a.detach().double().pow(2).sum(0)

                def _hook_gu(
                    grad: torch.Tensor,
                    e_idx: int = e,
                    n_v: float = n_val,
                    ws: torch.Tensor = w_sum,
                    w2s: torch.Tensor = w2_s,
                    xs: torch.Tensor = x_sq,
                ) -> None:
                    st['cnt'][e_idx] += n_v
                    st['mass'][e_idx] += ws
                    st['w2_sum'][e_idx] += w2s
                    st['xgu'][e_idx] += xs
                    st['g2_gu'][e_idx] += grad.detach().double().pow(2).sum(0)

                def _hook_dn(
                    grad: torch.Tensor,
                    e_idx: int = e,
                    asq: torch.Tensor = a_sq,
                ) -> None:
                    st['xdn'][e_idx] += asq
                    st['g2_dn'][e_idx] += grad.detach().double().pow(2).sum(0)

                y_gu.register_hook(_hook_gu)
                y_dn.register_hook(_hook_dn)
            out = out.index_add(0, tok, (y_dn * w[:, None]).to(out.dtype))
        return out

    ex.forward = fwd
    return lambda: ex.__dict__.pop('forward', None)


def _wrap_submodules_checkpoint(layer: nn.Module) -> Callable[[], None]:
    """Wrap attention/MLP submodules with non-reentrant gradient checkpointing for 10 GB VRAM."""
    restorers: list[Callable[[], None]] = []
    for attr in ('self_attn', 'linear_attn', 'mlp'):
        mod = getattr(layer, attr, None)
        if mod is None:
            continue
        orig_fwd = mod.forward

        def make_ckpt_fwd(fn: Callable[..., Any]) -> Callable[..., Any]:
            def ckpt_fwd(*args: Any, **kwargs: Any) -> Any:
                # checkpoint accepts positional args only; capture kwargs via closure.
                def wrapped(*pargs: Any) -> Any:
                    return fn(*pargs, **kwargs)
                return torch.utils.checkpoint.checkpoint(wrapped, *args, use_reentrant=False)
            return ckpt_fwd

        mod.forward = make_ckpt_fwd(orig_fwd)
        restorers.append(lambda m=mod: m.__dict__.pop('forward', None))

    def restore() -> None:
        for r in restorers:
            r()

    return restore


class _StreamStore:
    """Stores per-layer residual input tensors in CPU RAM or spills them to disk (auto-cleaned)."""

    def __init__(self, n_layers: int, spill: bool = False, spill_dir: str | None = None) -> None:
        self.n_layers = n_layers
        self.spill = spill
        self._owns_dir = False
        self.spill_dir = spill_dir
        self._mem: dict[int, list[torch.Tensor]] = {}
        if self.spill:
            if self.spill_dir is None:
                self.spill_dir = tempfile.mkdtemp(prefix='bcq_fisher_')
                self._owns_dir = True
            else:
                os.makedirs(self.spill_dir, exist_ok=True)

    def put(self, layer_idx: int, rows: list[torch.Tensor]) -> None:
        if self.spill:
            assert self.spill_dir is not None
            path = os.path.join(self.spill_dir, f'h_L{layer_idx:03d}.pt')
            tmp = path + '.tmp'
            torch.save(rows, tmp)
            os.replace(tmp, path)
        else:
            self._mem[layer_idx] = rows

    def pop(self, layer_idx: int) -> list[torch.Tensor]:
        if self.spill:
            assert self.spill_dir is not None
            path = os.path.join(self.spill_dir, f'h_L{layer_idx:03d}.pt')
            rows = torch.load(path, map_location='cpu')
            os.remove(path)
            return rows
        return self._mem.pop(layer_idx)

    def cleanup(self) -> None:
        self._mem.clear()
        if self._owns_dir and self.spill_dir and os.path.isdir(self.spill_dir):
            shutil.rmtree(self.spill_dir, ignore_errors=True)


def _freeze_layer_params(layer: nn.Module) -> None:
    for p in layer.parameters():
        p.requires_grad_(False)


def _head_ce_grad(
    h_final_rows: list[torch.Tensor],
    ids: torch.Tensor,
    mixer_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    lm_head_weight: torch.Tensor,
    dev: torch.device | str,
    bs: int = 1,
    tchunk: int = 256,
    valid_mask: torch.Tensor | None = None,
    loss_mode: str = 'ce',
    ref_top64: dict[str, torch.Tensor] | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[list[torch.Tensor], float, int]:
    """Compute exact dL/dh_final via token-chunked head cross-entropy (or top-64 KL).

    Returns (dh_rows_cpu, total_loss, n_scored_tokens).
    """
    n_seq, seq_len = ids.shape
    V = lm_head_weight.shape[0]
    dh_rows: list[torch.Tensor] = []
    total_loss = 0.0
    n_tok = 0

    for b0 in range(0, n_seq, bs):
        b1 = min(n_seq, b0 + bs)
        h_raw = torch.cat(h_final_rows[b0:b1], dim=0)
        h_b_orig_dtype = h_raw.dtype
        h_b = h_raw.to(dev, dtype=compute_dtype or h_b_orig_dtype)
        # Track grad only on h_b (not mixer/head weights).
        h_in = h_b.detach().requires_grad_(True)
        labels = ids[b0:b1, 1:].to(dev).long()
        vm = valid_mask[b0:b1, 1:].to(dev).bool() if valid_mask is not None else None
        t_pred = labels.shape[1]

        if mixer_fn is not None:
            with torch.enable_grad():
                x_b = mixer_fn(h_in)
            dx_b = torch.zeros_like(x_b)
        else:
            x_b = h_in
            dx_b = torch.zeros_like(h_in)

        if t_pred > 0:
            W_h = lm_head_weight.detach()
            for t0 in range(0, t_pred, tchunk):
                t1 = min(t_pred, t0 + tchunk)
                x_c = x_b[:, t0:t1].detach().requires_grad_(True)
                with torch.enable_grad():
                    # Compute logits in fp32 for numerically exact CE / KL gradients.
                    lg_c = F.linear(x_c.float(), W_h.float())
                    if loss_mode in ('ce', 'nll'):
                        lbl_c = labels[:, t0:t1]
                        if vm is not None:
                            vm_c = vm[:, t0:t1]
                            loss_tok = F.cross_entropy(
                                lg_c.reshape(-1, V), lbl_c.reshape(-1), reduction='none'
                            ).view_as(lbl_c)
                            loss_c = (loss_tok * vm_c.float()).sum()
                            n_tok += int(vm_c.sum().item())
                        else:
                            loss_c = F.cross_entropy(
                                lg_c.reshape(-1, V), lbl_c.reshape(-1), reduction='sum'
                            )
                            n_tok += int(lbl_c.numel())
                    elif loss_mode == 'kl':
                        if ref_top64 is None:
                            raise ValueError("loss_mode='kl' requires ref_top64")
                        lp_ref = ref_top64['lp'][b0:b1, t0:t1].to(dev).float()
                        id_ref = ref_top64['id'][b0:b1, t0:t1].to(dev).long()
                        ls = torch.log_softmax(lg_c, dim=-1)
                        q = ls.gather(-1, id_ref).exp()
                        p = lp_ref.exp()
                        pt = (1.0 - p.sum(-1)).clamp_min(1e-10)
                        qt = (1.0 - q.sum(-1)).clamp_min(1e-10)
                        kl_tok = (p * (lp_ref - ls.gather(-1, id_ref))).sum(-1) + pt * (pt.log() - qt.log())
                        if vm is not None:
                            vm_c = vm[:, t0:t1]
                            loss_c = (kl_tok * vm_c.float()).sum()
                            n_tok += int(vm_c.sum().item())
                        else:
                            loss_c = kl_tok.sum()
                            n_tok += int(kl_tok.numel())
                    else:
                        raise ValueError(f'Unknown loss_mode: {loss_mode!r}')
                if loss_c.requires_grad:
                    (dx_c,) = torch.autograd.grad(loss_c, (x_c,))
                    dx_b[:, t0:t1] = dx_c.to(dx_b.dtype)
                total_loss += float(loss_c.detach().item())

        if mixer_fn is not None:
            (dh_b,) = torch.autograd.grad(x_b, (h_in,), grad_outputs=dx_b)
        else:
            dh_b = dx_b
        dh_rows.extend(list(dh_b.detach().to('cpu', h_b_orig_dtype).split(1, dim=0)))

    return dh_rows, total_loss, n_tok


def collect_fisher_hout(
    *,
    n_layers: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    ids: torch.Tensor,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    load_layer_fn: Callable[[int], nn.Module],
    unload_layer_fn: Callable[[int], None],
    run_layer_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
    get_head_fn: Callable[[], torch.Tensor],
    release_head_fn: Callable[[], None],
    mixer_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    dev: torch.device | str = 'cpu',
    bs: int = 1,
    tchunk: int = 256,
    stream_dtype: torch.dtype | None = None,
    save_dtype: torch.dtype = torch.float32,
    use_checkpoint: bool = False,
    spill: bool = False,
    spill_dir: str | None = None,
    max_ram_gib: float = 12.0,
    valid_mask: torch.Tensor | None = None,
    loss_mode: str = 'ce',
    ref_top64: dict[str, torch.Tensor] | None = None,
    eb_k0: float = 0.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 1-layer-on-GPU forward stream + single reverse pass to collect diagonal H_out Fisher.

    Returns a dictionary ready for torch.save('fisher_hout.pt'):
      {
        'meta': {...},
        'layers': {
          L: {
            'g2_gu': Tensor[E, 2*I],      # sum_{t in e} (dL/dy_gu)^2
            'g2_dn': Tensor[E, Hd],       # sum_{t in e} (dL/dy_dn)^2
            'cnt': Tensor[E],             # routed hit counts
            'mass': Tensor[E],            # sum routing weights
            'w2_sum': Tensor[E],          # sum squared routing weights
            'imp_gu': Tensor[E],          # cnt-free forward importance (matches P1)
            'imp_dn': Tensor[E],
            'F_gu': Tensor[E],            # total diagonal Fisher (contains cnt & w^2)
            'F_dn': Tensor[E],
            'F_gu_cond': Tensor[E],       # per-hit conditional Fisher (cnt-free)
            'F_dn_cond': Tensor[E],
            'sens_gu_unw': Tensor[E],     # cnt-free AND routing-weight-free Fisher sensitivity
            'sens_dn_unw': Tensor[E],
            'g2_eff_gu': Tensor[E],       # row-energy-weighted mean E[(dL/dy_gu)^2 | e]
            'g2_eff_dn': Tensor[E],
            'norm_imp_gu': Tensor[E],     # F_gu / sum(F_gu)
            'norm_imp_dn': Tensor[E],     # F_dn / sum(F_dn)
          }, ...
        }
      }
    """
    n_seq, seq_len = ids.shape
    embed_rows: list[torch.Tensor] = []
    compute_dtype: torch.dtype | None = None
    with torch.no_grad():
        for b0 in range(0, n_seq, bs):
            b1 = min(n_seq, b0 + bs)
            h0 = embed_fn(ids[b0:b1]).detach().cpu()
            if compute_dtype is None:
                compute_dtype = h0.dtype
            if stream_dtype is not None:
                h0 = h0.to(stream_dtype)
            embed_rows.extend(list(h0.split(1, dim=0)))

    # Decide automatically whether to spill residual streams to disk to protect 32 GB host RAM.
    row_bytes = sum(r.numel() * r.element_size() for r in embed_rows)
    est_ram_gib = (row_bytes * n_layers) / float(2 ** 30)
    use_spill = bool(spill or est_ram_gib > max_ram_gib)
    store = _StreamStore(n_layers, spill=use_spill, spill_dir=spill_dir)
    if verbose and use_spill:
        _log(f'fisher: est stream RAM {est_ram_gib:.2f} GiB > {max_ram_gib:.2f} GiB -> spilling to {store.spill_dir}')

    try:
        # ---- Pass 1: layer-major no_grad forward, saving each layer's input h_in[L] ----
        h_cur = embed_rows
        for L in range(n_layers):
            t0 = time.time()
            store.put(L, h_cur)
            layer = load_layer_fn(L)
            _freeze_layer_params(layer)
            h_next: list[torch.Tensor] = []
            with torch.no_grad():
                for b0 in range(0, n_seq, bs):
                    b1 = min(n_seq, b0 + bs)
                    h_b = torch.cat(h_cur[b0:b1], dim=0).to(dev, dtype=compute_dtype)
                    y_b = run_layer_fn(layer, h_b, ids[b0:b1].to(dev))
                    y_cpu = y_b.detach().cpu()
                    if stream_dtype is not None:
                        y_cpu = y_cpu.to(stream_dtype)
                    h_next.extend(list(y_cpu.split(1, dim=0)))
            unload_layer_fn(L)
            h_cur = h_next
            if verbose:
                _log(f'fisher fwd layer {L:02d}/{n_layers - 1:02d}: {time.time() - t0:.1f}s')

        # ---- Head pass: chunked CE (or KL) gradient dL/dh_final, then free lm_head ----
        t0 = time.time()
        head_w = get_head_fn()
        dh_cur, total_loss, n_tok = _head_ce_grad(
            h_cur, ids, mixer_fn, head_w, dev, bs=bs, tchunk=tchunk,
            valid_mask=valid_mask, loss_mode=loss_mode, ref_top64=ref_top64,
            compute_dtype=compute_dtype,
        )
        del head_w, h_cur
        release_head_fn()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if verbose:
            _log(f'fisher head ({loss_mode}): loss/tok {total_loss / max(n_tok, 1):.4f} '
                 f'({n_tok} tok, {time.time() - t0:.1f}s)')

        # ---- Pass 2: single layer-major reverse pass (L = n_layers-1 .. 0) ----
        layers_out: dict[int, dict[str, torch.Tensor]] = {}
        for L in range(n_layers - 1, -1, -1):
            t0 = time.time()
            h_in_rows = store.pop(L)
            layer = load_layer_fn(L)
            _freeze_layer_params(layer)
            st = {
                'g2_gu': torch.zeros(num_experts, 2 * inter_size, device=dev, dtype=torch.float64),
                'g2_dn': torch.zeros(num_experts, hidden_size, device=dev, dtype=torch.float64),
                'cnt': torch.zeros(num_experts, device=dev, dtype=torch.float64),
                'mass': torch.zeros(num_experts, device=dev, dtype=torch.float64),
                'w2_sum': torch.zeros(num_experts, device=dev, dtype=torch.float64),
                'xgu': torch.zeros(num_experts, hidden_size, device=dev, dtype=torch.float64),
                'xdn': torch.zeros(num_experts, inter_size, device=dev, dtype=torch.float64),
            }
            unpatch = patch_experts_fisher(layer, st)
            unckpt = _wrap_submodules_checkpoint(layer) if use_checkpoint else (lambda: None)
            dh_prev: list[torch.Tensor] = []
            try:
                for b0 in range(0, n_seq, bs):
                    b1 = min(n_seq, b0 + bs)
                    h_raw = torch.cat(h_in_rows[b0:b1], dim=0)
                    orig_dt = h_raw.dtype
                    h_b = h_raw.to(dev, dtype=compute_dtype or orig_dt)
                    h_req = h_b.detach().requires_grad_(True)
                    dh_b = torch.cat(dh_cur[b0:b1], dim=0).to(dev, dtype=compute_dtype or orig_dt)
                    with torch.enable_grad():
                        y_b = run_layer_fn(layer, h_req, ids[b0:b1].to(dev))
                    (dh_in_b,) = torch.autograd.grad(y_b, (h_req,), grad_outputs=dh_b)
                    dh_prev.extend(list(dh_in_b.detach().to('cpu', orig_dt).split(1, dim=0)))
                    del h_raw, h_b, h_req, dh_b, y_b, dh_in_b
            finally:
                unckpt()
                unpatch()

            ex = layer.mlp.experts
            cnt_safe = st['cnt'].clamp_min(1.0)
            ex2_gu = st['xgu'] / cnt_safe[:, None]
            ex2_dn = st['xdn'] / cnt_safe[:, None]
            sc_gu = compute_expert_fisher_scores(
                st['g2_gu'], ex2_gu, ex.gate_up_proj, st['cnt'], st['w2_sum'], n_tok, eb_k0=eb_k0
            )
            sc_dn = compute_expert_fisher_scores(
                st['g2_dn'], ex2_dn, ex.down_proj, st['cnt'], st['w2_sum'], n_tok, eb_k0=eb_k0
            )
            norm_gu = sc_gu['F_tot'] / sc_gu['F_tot'].sum().clamp_min(1e-30)
            norm_dn = sc_dn['F_tot'] / sc_dn['F_tot'].sum().clamp_min(1e-30)

            layers_out[L] = {
                'g2_gu': st['g2_gu'].to('cpu', save_dtype),
                'g2_dn': st['g2_dn'].to('cpu', save_dtype),
                'cnt': st['cnt'].cpu().float(),
                'mass': st['mass'].cpu().float(),
                'w2_sum': st['w2_sum'].cpu().float(),
                'imp_gu': sc_gu['row_imp'].cpu().float(),
                'imp_dn': sc_dn['row_imp'].cpu().float(),
                'F_gu': sc_gu['F_tot'].cpu().float(),
                'F_dn': sc_dn['F_tot'].cpu().float(),
                'F_gu_cond': sc_gu['F_cond'].cpu().float(),
                'F_dn_cond': sc_dn['F_cond'].cpu().float(),
                'sens_gu_unw': sc_gu['sens_unw'].cpu().float(),
                'sens_dn_unw': sc_dn['sens_unw'].cpu().float(),
                'g2_eff_gu': sc_gu['g2_eff'].cpu().float(),
                'g2_eff_dn': sc_dn['g2_eff'].cpu().float(),
                'norm_imp_gu': norm_gu.cpu().float(),
                'norm_imp_dn': norm_dn.cpu().float(),
            }
            unload_layer_fn(L)
            dh_cur = dh_prev
            del h_in_rows, st
            if verbose:
                f_gu_sum = float(layers_out[L]['F_gu'].sum().item())
                f_dn_sum = float(layers_out[L]['F_dn'].sum().item())
                _log(f'fisher bwd layer {L:02d}/{n_layers - 1:02d}: {time.time() - t0:.1f}s '
                     f'F_gu={f_gu_sum:.3e} F_dn={f_dn_sum:.3e}')

        return {
            'meta': {
                'format': 'bcq-fisher-hout/1',
                'loss_mode': loss_mode,
                'loss_reduction': 'sum_per_token',
                'total_loss': float(total_loss),
                'loss_per_token': float(total_loss / max(n_tok, 1)),
                'n_seq': int(n_seq),
                'seq_len': int(seq_len),
                'n_tok': int(n_tok),
                'n_layers': int(n_layers),
                'num_experts': int(num_experts),
                'hidden_size': int(hidden_size),
                'inter_size': int(inter_size),
                'eb_k0': float(eb_k0),
                'save_dtype': str(save_dtype),
            },
            'layers': layers_out,
        }
    finally:
        store.cleanup()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work'))
    p.add_argument('--corpus', default=None, help='path to corpus.pt (default: <work>/corpus.pt)')
    p.add_argument('--split', choices=('calib', 'eval'), default='calib')
    p.add_argument('--rows', type=int, default=16, help='number of sequences to sample evenly from split')
    p.add_argument('--out', default=None, help='output path (default: <work>/fisher_hout.pt)')
    p.add_argument('--bs', type=int, default=1, help='micro-batch size (1 recommended for 10 GB VRAM)')
    p.add_argument('--tchunk', type=int, default=256, help='token chunk size for lm_head CE backward')
    p.add_argument('--loss', choices=('ce', 'kl'), default='ce', help='empirical Fisher loss (default: ce)')
    p.add_argument('--ref', default=None, help='ref_top64.pt (only needed for --loss kl)')
    p.add_argument('--stream-dtype', choices=('float32', 'bfloat16', 'float16'), default='bfloat16',
                   help='dtype for saved per-layer residual streams (default: bfloat16 to cut RAM/disk 2x)')
    p.add_argument('--save-dtype', choices=('float32', 'float16'), default='float32')
    p.add_argument('--checkpoint', action='store_true',
                   help='enable sub-module gradient checkpointing during the single-layer reverse pass')
    p.add_argument('--spill', action='store_true', help='always spill residual streams to disk')
    p.add_argument('--spill-dir', default=None, help='scratch dir for spilled residual streams')
    p.add_argument('--max-ram-gib', type=float, default=12.0, help='auto-spill streams above this RAM estimate')
    p.add_argument('--eb-k0', type=float, default=0.0, help='optional Empirical-Bayes shrinkage pseudo-count')
    a = p.parse_args(argv)

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bcq_quant as Q

    corp_path = a.corpus or os.path.join(a.work, 'corpus.pt')
    out_path = a.out or os.path.join(a.work, 'fisher_hout.pt')
    corp = torch.load(corp_path, map_location='cpu')
    all_ids = corp[a.split]
    if a.rows and a.rows < len(all_ids):
        step = max(1, len(all_ids) // a.rows)
        pick = list(range(0, len(all_ids), step))[:a.rows]
        ids = all_ids[pick]
    else:
        ids = all_ids
        pick = list(range(len(all_ids)))

    ref_top64 = None
    if a.loss == 'kl':
        ref_path = a.ref or os.path.join(a.work, 'ref_top64.pt')
        ref_full = torch.load(ref_path, map_location='cpu')
        ref_top64 = {'lp': ref_full['lp'][pick], 'id': ref_full['id'][pick]}

    lm = Q.LM(a.src)
    stream_dt = getattr(torch, a.stream_dtype)
    save_dt = getattr(torch, a.save_dtype)

    res = collect_fisher_hout(
        n_layers=lm.n_layers,
        num_experts=lm.cfg.num_experts,
        hidden_size=lm.cfg.hidden_size,
        inter_size=lm.cfg.moe_intermediate_size,
        ids=ids,
        embed_fn=lm.embed_ids,
        load_layer_fn=lm.load_layer,
        unload_layer_fn=lm.unload_layer,
        run_layer_fn=lm.run_layer,
        get_head_fn=lm.head,
        release_head_fn=lambda: setattr(lm, 'lm_head', None),
        mixer_fn=lm.model.hyper_connection_mixer,
        dev=lm.dev,
        bs=a.bs,
        tchunk=a.tchunk,
        stream_dtype=stream_dt,
        save_dtype=save_dt,
        use_checkpoint=a.checkpoint,
        spill=a.spill,
        spill_dir=a.spill_dir,
        max_ram_gib=a.max_ram_gib,
        loss_mode=a.loss,
        ref_top64=ref_top64,
        eb_k0=a.eb_k0,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + '.tmp'
    torch.save(res, tmp)
    os.replace(tmp, out_path)
    sz_mb = os.path.getsize(out_path) / (1024 ** 2)
    _log(f'fisher saved {out_path} ({sz_mb:.2f} MiB), n_tok={res["meta"]["n_tok"]}, '
         f'loss/tok={res["meta"]["loss_per_token"]:.4f}')


if __name__ == '__main__':
    main()
