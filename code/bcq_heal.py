#!/usr/bin/env python3
"""bcq-heal: +0 B end-to-end forward-KL row-scale healing (FITQ 2.0 `fitq heal` -> BCQ V5-2A `f16` `s_row`).

Freezes all quantized weight codes, codebooks, levels, router weights, norms, and `u8` group multipliers `q_g`.
Optimizes ONLY per-row FP32 log-scale multipliers `log_m` (clamped to [-clamp_log_m, +clamp_log_m]), folded
back into existing per-row scales with ZERO byte overhead and ZERO shader changes:
  - BCQ V5-2A `u8` expert tensors: `scale_g = q_g * s_row`, `q_g` frozen, `s_row_new = f16(exp(log_m) * s_row)`.
  - Dense trunk tensors (`q8r`, `q6r`): per-row-per-group `f16` scales multiplied by `exp(log_m)` and rounded to `f16`.

Memory architecture for RTX 3080 10 GB + 32 GB RAM:
  - Master `log_m` parameters and AdamW optimizer state live on CPU (~80 MiB params + ~160 MiB state for `down`
    across all 40 Qwen4 layers; ~2-3 MiB active on GPU per layer).
  - Forward pass runs with `torch.no_grad()`, streaming strictly 1 layer at a time onto GPU and saving only
    the layer boundary hidden states on CPU.
  - Head forward/backward uses an exact chunked analytic gradient for sparse top-K forward KL (+ tail bucket),
    never materializing a `[N, V]` autograd graph.
  - `lm_head` and decoder layers never coexist on GPU.
  - Backward pass streams layers `L-1` down to `0`, recomputing 1 layer's forward with autograd enabled to
    propagate `dL/dh` and accumulate exact `dL/d(log_m)` into CPU master gradients, then frees the layer.

Subcommands:
  heal           run end-to-end forward-KL row-scale healing on a qdir, emit to a NEW --out dir (or rollback)
  build-teacher  build a cached top-K teacher .pt file from BF16 LM + token .pt (disjoint train/val/guard)
  budget         print peak-VRAM and host-RAM budget for 40-layer Qwen4-35B-A3B on RTX 3080 10 GB
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcq_codecs as C  # noqa: E402
from bcq_ref import read_tokens  # noqa: E402

TARGET_MODES: tuple[str, ...] = ('down', 'experts', 'trunk_out', 'all')

_TRUNK_OUT_RE = re.compile(r'^(self_attn\.o_proj|linear_attn\.out_proj|mlp\.shared_expert\.down_proj)\.weight$')
_TRUNK_ALL_RE = re.compile(
    r'^(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)'
    r'|mlp\.shared_expert\.(gate|up|down)_proj)\.weight$'
)


def log(*a: Any) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ======================================================================================
# Scale decomposition, +0 B folding (V5-2A u8 `s_row` & trunk `f16`), and invariants
# ======================================================================================

def decompose_u8_scales(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose group scales `[..., R, ng]` onto the BCQ V5-2A u8 grid matching `bcq_codecs.u8_scales`.

    Returns `(q_g [..., R, ng] float32 in {0..255}, s_row [..., R, 1] float16)`.
    Dead/sub-fp16 rows store `s_row == 0` and decode to 0 without NaN/Inf.
    """
    sf = s.float()
    smax = sf.amax(-1, keepdim=True)
    srow = (smax / 255.0).half()
    den = torch.where(srow > 0, srow, torch.ones_like(srow)).float()
    q = torch.clamp(torch.round(sf / den), 1.0, 255.0)
    q = torch.where(srow > 0, q, torch.zeros_like(q))
    return q, srow


def fold_row_multiplier_u8(
    s_orig: torch.Tensor,
    m_r: torch.Tensor,
    *,
    keep_q: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold per-row multiplier `m_r [..., R]` into V5-2A u8 scales by updating ONLY `f16` `s_row`.

    With `keep_q=True` (default), `q_g` is strictly frozen so only `s_row` changes (+0 B overhead,
    zero shader change, and `bcq_pack.u8_scale_bytes` recovers `q_g` and `s_row_new` bit-for-bit
    on every non-dead row where `q_g.max() == 255`).
    Returns `(scales_fp32, s_row_new_f16, q_g)`.
    """
    q_orig, srow_orig = decompose_u8_scales(s_orig)
    m = m_r.float().unsqueeze(-1)
    if keep_q:
        q = q_orig
        srow_cand = (srow_orig.float() * m).half()
        # Guard against f16 overflow or underflow-to-zero on live rows.
        bad = (srow_orig > 0) & ((~torch.isfinite(srow_cand)) | (srow_cand <= 0))
        srow_new = torch.where(bad, srow_orig, srow_cand)
        srow_new = torch.where(srow_orig > 0, srow_new, torch.zeros_like(srow_new))
        s_new = q * srow_new.float()
    else:
        scaled = s_orig.float() * m
        q, srow_new = decompose_u8_scales(scaled)
        s_new = q * srow_new.float()
    return s_new, srow_new, q


def fold_row_multiplier_fp16(s_orig: torch.Tensor, m_r: torch.Tensor) -> torch.Tensor:
    """Fold per-row multiplier `m_r [..., R]` into dense trunk per-group `f16` scales."""
    sf = s_orig.float()
    m = m_r.float().unsqueeze(-1)
    s_cand = (sf * m).half()
    bad = (sf > 0) & ((~torch.isfinite(s_cand)) | (s_cand <= 0))
    s_new = torch.where(bad, sf.half(), s_cand)
    return s_new.float().to(s_orig.dtype)


def is_expert_key(key: str) -> bool:
    return key.startswith('experts.')


def select_target_keys(pk: dict[str, Any], targets: str = 'down') -> list[str]:
    """Select packed-dict keys whose per-row scales will be healed.

    Router (`mlp.gate.weight`), `shared_expert_gate`, `in_proj_a/b`, hyper-connections, norms,
    codebooks, and `lm_head` are always kept frozen.
    """
    if targets not in TARGET_MODES:
        raise ValueError(f'targets must be one of {TARGET_MODES}, got {targets!r}')
    selected: list[str] = []
    for k, v in pk.items():
        if k.startswith('cb_') or k == 'norms' or not isinstance(v, dict) or 'scales' not in v:
            continue
        if targets == 'down':
            ok = k.startswith('experts.down.')
        elif targets == 'experts':
            ok = k.startswith('experts.gate_up.') or k.startswith('experts.down.')
        elif targets == 'trunk_out':
            ok = bool(_TRUNK_OUT_RE.match(k))
        else:  # 'all'
            ok = k.startswith('experts.') or bool(_TRUNK_ALL_RE.match(k))
        if ok:
            selected.append(k)
    return sorted(selected)


def apply_log_m_to_layer_pk(
    pk: dict[str, Any],
    layer_log_m: dict[str, torch.Tensor],
    *,
    expert_scales: str = 'u8',
    trunk_scales: str = 'fp16',
    clamp_log_m: float = 0.25,
) -> dict[str, Any]:
    """Return a shallow-copied layer `pk` dict with clamped `exp(log_m)` folded into rounded scales.

    Never mutates `pk` in place. All codes, codebooks, levels, norms, and metadata are preserved verbatim.
    """
    out: dict[str, Any] = {}
    for k, v in pk.items():
        if k not in layer_log_m or not isinstance(v, dict) or 'scales' not in v:
            out[k] = v
            continue
        lm = layer_log_m[k].detach().float().cpu().clamp(-clamp_log_m, clamp_log_m)
        m = lm.exp()
        s_orig = v['scales'].detach().cpu()
        mode = expert_scales if is_expert_key(k) else trunk_scales
        if mode == 'u8':
            s_new, _srow, _q = fold_row_multiplier_u8(s_orig, m, keep_q=True)
            s_new = s_new.to(s_orig.dtype)
        elif mode == 'fp16':
            s_new = fold_row_multiplier_fp16(s_orig, m)
        else:
            raise ValueError(f'unknown scale mode: {mode!r}')
        d = dict(v)
        d['scales'] = s_new
        out[k] = d
    return out


def verify_scale_invariants(
    orig_pk: dict[str, Any],
    healed_pk: dict[str, Any],
    *,
    expert_scales: str = 'u8',
    trunk_scales: str = 'fp16',
) -> dict[str, Any]:
    """Verify +0 B invariants: identical shapes/dtypes/codes, frozen `q_g` on u8 tensors, finite scales."""
    if set(orig_pk.keys()) != set(healed_pk.keys()):
        raise AssertionError('healed layer dict keys changed')
    n_changed_tensors = 0
    n_changed_rows = 0
    max_srow_ratio = 1.0
    for k, ov in orig_pk.items():
        hv = healed_pk[k]
        if not isinstance(ov, dict) or 'scales' not in ov:
            continue
        assert torch.equal(ov['codes'], hv['codes']), f'{k}: quantized codes changed!'
        assert ov['scales'].shape == hv['scales'].shape, f'{k}: scales shape changed!'
        assert ov['scales'].dtype == hv['scales'].dtype, f'{k}: scales dtype changed!'
        assert torch.isfinite(hv['scales']).all(), f'{k}: non-finite healed scales!'
        if 'meta' in ov:
            assert ov['meta'] == hv['meta'], f'{k}: metadata changed!'
        mode = expert_scales if is_expert_key(k) else trunk_scales
        if mode == 'u8':
            q0, sr0 = decompose_u8_scales(ov['scales'])
            q1, sr1 = decompose_u8_scales(hv['scales'])
            assert torch.equal(q0, q1), f'{k}: u8 group multipliers q_g changed!'
            # Verify exact roundtrip through bcq_codecs.u8_scales.
            rt = C.u8_scales(hv['scales'].float())
            assert torch.allclose(rt, hv['scales'].float(), atol=0.0, rtol=0.0), f'{k}: u8_scales roundtrip mismatch'
            changed = (sr0 != sr1).squeeze(-1)
            if changed.any():
                n_changed_tensors += 1
                n_changed_rows += int(changed.sum().item())
                live = (sr0 > 0) & (sr1 > 0)
                if live.any():
                    ratios = torch.maximum(sr1[live].float() / sr0[live].float(), sr0[live].float() / sr1[live].float())
                    max_srow_ratio = max(max_srow_ratio, float(ratios.max().item()))
        else:
            s_half = hv['scales'].float().half().float()
            assert torch.equal(s_half, hv['scales'].float()), f'{k}: trunk scale not exact f16!'
            changed = (ov['scales'] != hv['scales']).any(dim=-1)
            if changed.any():
                n_changed_tensors += 1
                n_changed_rows += int(changed.sum().item())
    return {
        'changed_tensors': n_changed_tensors,
        'changed_rows': n_changed_rows,
        'max_srow_ratio': round(max_srow_ratio, 6),
    }


def make_layer_log_m_template(pk: dict[str, Any], target_keys: list[str]) -> dict[str, torch.Tensor]:
    """Allocate CPU FP32 zero-initialized `log_m` tensors `[n, R]` for one layer's target keys."""
    return {
        k: torch.zeros(pk[k]['scales'].shape[:-1], dtype=torch.float32, device='cpu')
        for k in target_keys
    }


# ======================================================================================
# Sparse top-K forward KL loss & chunked analytic head gradient (zero [N, V] graph)
# ======================================================================================

def _teacher_log_probs(ref_lp: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 1.0:
        return ref_lp.float()
    return torch.log_softmax(ref_lp.float() / float(temperature), dim=-1)


def sparse_forward_kl(
    logits: torch.Tensor,
    ref_lp: torch.Tensor,
    ref_id: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact sparse top-K forward KL `D_KL(p_teacher || p_student)` + tail bucket, matching `bcq_eval6.py`.

    Shapes: `logits [N, V]`, `ref_lp [N, K]`, `ref_id [N, K]` -> returns `[N]` float32.
    """
    inv_t = 1.0 / float(temperature)
    lq = torch.log_softmax(logits.float() * inv_t, dim=-1)
    lqi = lq.gather(-1, ref_id.long())
    lp = _teacher_log_probs(ref_lp, temperature)
    p = lp.exp()
    q = lqi.exp()
    if temperature == 1.0:
        pt = (1.0 - p.sum(dim=-1)).clamp_min(0.0)
        qt = (1.0 - q.sum(dim=-1)).clamp_min(1e-30)
        tail = torch.where(
            pt > 1e-12,
            pt * (pt.clamp_min(1e-30).log() - qt.log()),
            torch.zeros_like(pt),
        )
    else:
        tail = torch.zeros_like(p[:, 0])
    kl = (p * (lp - lqi)).sum(dim=-1) + tail
    return kl * (float(temperature) ** 2)


def chunked_sparse_kl_head_grad(
    h_final: torch.Tensor,
    head_weight: torch.Tensor,
    ref_lp: torch.Tensor,
    ref_id: torch.Tensor,
    *,
    mixer_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    score_mask: torch.Tensor | None = None,
    total_step_tokens: int | None = None,
    logit_chunk: int = 128,
    temperature: float = 1.0,
    sign: float = 1.0,
) -> tuple[torch.Tensor | None, float, int]:
    """Compute exact analytic `dL/dh_final` for sparse top-K forward KL without storing a `[N, V]` graph.

    For `T=1.0`, exact derivative of `KL(p || q)` wrt student logit `z_v` (with tail bucket `p_t, q_t`) is:
      - `v in topK`: `q_v - p_v`
      - `v not in topK`: `q_v * (1 - p_t / q_t)` (when `p_t > 1e-12`, else `q_v`).

    For `T != 1.0`, temperature-scaled KL uses normalized teacher top-K probabilities and `T^2` scaling:
      `dL/dz_v = T * (q_v - p_v)` (with `p_v = 0` outside top-K).

    Returns `(g_h_final [B, T, D] or None if no scored tokens, kl_sum, n_scored_tokens)`.
    """
    orig_shape = h_final.shape
    B, T = orig_shape[0], orig_shape[1]
    N = B * T
    dev = h_final.device
    lp_flat = ref_lp.reshape(N, -1)
    id_flat = ref_id.reshape(N, -1)
    if score_mask is None:
        mask_flat = torch.ones(N, dtype=torch.bool, device=dev)
    else:
        mask_flat = score_mask.reshape(N).to(device=dev, dtype=torch.bool)
    n_tok = int(mask_flat.sum().item())
    if n_tok == 0:
        return None, 0.0, 0
    denom = float(max(1, n_tok if total_step_tokens is None else int(total_step_tokens)))
    scale = float(sign) / denom
    inv_t = 1.0 / float(temperature)

    # Forward through tiny mixer (e.g. Qwen4 hyper_connection_mixer) with autograd enabled ONLY for mixer.
    h_leaf = h_final.detach().requires_grad_(mixer_fn is not None)
    x_full = mixer_fn(h_leaf) if mixer_fn is not None else h_leaf
    x_flat = x_full.detach().reshape(N, -1)
    g_x_flat = torch.zeros_like(x_flat, dtype=torch.float32)

    hw = head_weight.to(dev)
    hw_f = hw.float() if hw.dtype != torch.float32 else hw
    active_idx = mask_flat.nonzero(as_tuple=False).squeeze(-1)
    kl_sum = 0.0

    for c0 in range(0, n_tok, logit_chunk):
        c1 = min(n_tok, c0 + logit_chunk)
        idx = active_idx[c0:c1]
        xc = x_flat[idx].float()
        rid = id_flat[idx.to(id_flat.device)].to(dev).long()
        rlp = lp_flat[idx.to(lp_flat.device)].to(dev).float()

        logits = F.linear(xc, hw_f) * inv_t
        lq = torch.log_softmax(logits, dim=-1)
        q = lq.exp()
        lqi = lq.gather(-1, rid)
        qi = lqi.exp()
        lp = _teacher_log_probs(rlp, temperature)
        p = lp.exp()

        if temperature == 1.0:
            pt = (1.0 - p.sum(dim=-1)).clamp_min(0.0)
            # Cancellation-free tail mass: sum non-topK probabilities directly instead of
            # (1 - qi.sum()), which cancels to 0 on peaked FP32 tokens and blows up pt/qt.
            q.scatter_(1, rid, 0.0)
            qt = q.sum(dim=-1)
            has_tail = (pt > 1e-12) & (qt > 1e-30)
            qt_safe = qt.clamp_min(1e-30)
            tail = torch.where(
                has_tail,
                pt * (pt.clamp_min(1e-30).log() - qt_safe.log()),
                torch.zeros_like(pt),
            )
            kl = (p * (lp - lqi)).sum(dim=-1) + tail
            # Exact gradient: tail tokens get q_v * (1 - pt/qt) with q_v/qt <= 1 guaranteed;
            # top-K tokens get (q_i - p_i). Mutate q in place to save a [C, V] buffer.
            tail_fac = torch.where(has_tail, 1.0 - pt / qt_safe, torch.ones_like(pt))
            grad_z = q.mul_(tail_fac[:, None])
            grad_z.scatter_(1, rid, qi - p)
        else:
            kl = (p * (lp - lqi)).sum(dim=-1) * (float(temperature) ** 2)
            grad_z = q
            grad_z.scatter_add_(1, rid, -p)
            grad_z = grad_z * float(temperature)

        if not bool(torch.isfinite(kl).all().item()):
            raise RuntimeError('non-finite forward KL in chunked_sparse_kl_head_grad')
        kl_sum += float(kl.sum().item())
        grad_z = grad_z * scale
        g_x_flat[idx] = torch.mm(grad_z, hw_f)
        del logits, lq, q, grad_z

    g_x = g_x_flat.reshape(x_full.shape).to(x_full.dtype)
    if mixer_fn is not None:
        torch.autograd.backward(x_full, g_x)
        assert h_leaf.grad is not None
        g_h = h_leaf.grad.detach()
    else:
        g_h = g_x.detach()
    return g_h, kl_sum, n_tok


# ======================================================================================
# Teacher cache loading & BCQREF1 support
# ======================================================================================

def load_bcqref_teacher(
    tokens_path: str,
    ref_path: str,
    *,
    topk: int | None = None,
) -> dict[str, torch.Tensor]:
    """Load `BCQREF1` binary (`eval6.ref.bin`) + `BCQTOK1` (`eval6.tokens.bin`) into a teacher dict."""
    ids, ctx, first = read_tokens(tokens_path)
    n_chunks = ids.shape[0]
    with open(ref_path, 'rb') as f:
        magic = f.read(8)
        assert magic == b'BCQREF1\0', f'bad ref magic: {magic!r}'
        K, _V, N = struct.unpack('<3i', f.read(12))
    per = ctx - first
    assert N == n_chunks * per, f'ref has {N} records, tokens need {n_chunks}*{per}'
    k_use = K if topk is None else min(int(topk), K)
    rs = 8 * K + 4
    mm = np.memmap(ref_path, np.uint8, 'r', 20, (N, rs))
    lp = torch.zeros((n_chunks, ctx, k_use), dtype=torch.float32)
    rid = torch.zeros((n_chunks, ctx, k_use), dtype=torch.int32)
    mask = torch.zeros((n_chunks, ctx), dtype=torch.bool)
    for c in range(n_chunks):
        n0 = c * per
        rec = np.ascontiguousarray(mm[n0:n0 + per])
        ids_c = rec[:, :4 * k_use].copy().view(np.int32)
        lp_c = rec[:, 4 * K:4 * K + 4 * k_use].copy().view(np.float32)
        rid[c, first - 1:ctx - 1] = torch.from_numpy(ids_c)
        lp[c, first - 1:ctx - 1] = torch.from_numpy(lp_c)
        mask[c, first - 1:ctx - 1] = True
    return {'ids': ids, 'lp': lp, 'id': rid, 'mask': mask}


def load_teacher_dataset(
    *,
    cache_path: str | None = None,
    tokens_path: str | None = None,
    ref_path: str | None = None,
    corpus_path: str | None = None,
    topk: int | None = None,
) -> dict[str, torch.Tensor]:
    """Load a teacher dataset from (1) bcq_heal cache `.pt`, (2) BCQTOK1+BCQREF1, or (3) corpus.pt+ref_top64.pt."""
    if cache_path is not None:
        d = torch.load(cache_path, map_location='cpu')
        ids = d['ids'].long()
        lp = d['lp'].float()
        rid = d['id'].int()
        mask = d.get('mask', torch.ones(ids.shape, dtype=torch.bool)).bool()
        if topk is not None and topk < lp.shape[-1]:
            lp, rid = lp[..., :topk], rid[..., :topk]
        return {'ids': ids, 'lp': lp, 'id': rid, 'mask': mask}
    if tokens_path is not None and ref_path is not None:
        return load_bcqref_teacher(tokens_path, ref_path, topk=topk)
    if corpus_path is not None and ref_path is not None:
        corp = torch.load(corpus_path, map_location='cpu')
        ref = torch.load(ref_path, map_location='cpu')
        ids = corp['eval'].long()
        lp = ref['lp'].float()
        rid = ref['id'].int()
        if topk is not None and topk < lp.shape[-1]:
            lp, rid = lp[..., :topk], rid[..., :topk]
        mask = torch.ones(ids.shape, dtype=torch.bool)
        return {'ids': ids, 'lp': lp, 'id': rid, 'mask': mask}
    raise ValueError('specify --teacher cache.pt, (--tokens + --ref), or (--corpus + --ref)')


def slice_dataset(ds: dict[str, torch.Tensor], rows: list[int]) -> dict[str, torch.Tensor]:
    idx = torch.tensor(rows, dtype=torch.long)
    return {k: v[idx] for k, v in ds.items()}


def split_dataset(
    ds: dict[str, torch.Tensor],
    val_rows: int,
    guard_rows: int = 0,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Deterministically split dataset into disjoint `(train, val, guard)` row subsets."""
    n = int(ds['ids'].shape[0])
    assert n >= val_rows + guard_rows + 1, f'dataset has {n} rows; need > {val_rows + guard_rows}'
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    val_idx = sorted(order[:val_rows])
    guard_idx = sorted(order[val_rows:val_rows + guard_rows]) if guard_rows > 0 else []
    train_idx = sorted(order[val_rows + guard_rows:])
    guard = slice_dataset(ds, guard_idx) if guard_idx else None
    return slice_dataset(ds, train_idx), slice_dataset(ds, val_idx), guard


# ======================================================================================
# Row-scale output injection (exact equivalence for both unrotated and WHT32-rotated weights)
# ======================================================================================

def attach_row_scales(
    layer: nn.Module,
    layer_log_m: dict[str, torch.Tensor],
    *,
    clamp_log_m: float = 0.25,
) -> Callable[[], None]:
    """Attach differentiable row-scale multipliers `exp(clamp(log_m, -c, +c))` onto a layer's projections.

    Because `unrot` (WHT-32) operates strictly along the input dim `K` (row-by-row), multiplying
    every group scale of row `r` by `m_r` commutes EXACTLY with `unrot`:
      `unrot(diag(m) @ W_rot, sg) = diag(m) @ unrot(W_rot, sg) = diag(m) @ W_orig`.
    Thus multiplying projection outputs by `m_r` yields identical forward outputs and exact gradients
    `dL/d(log_m)` without keeping decoded weights in the autograd graph.
    """
    if not layer_log_m:
        return lambda: None

    # Map expert projection -> per-expert multiplier [E, R] (default 1.0 for untargeted experts).
    exp_m: dict[str, dict[int, torch.Tensor]] = {'gate_up': {}, 'down': {}}
    trunk_hooks = []

    def _mult(lm: torch.Tensor) -> torch.Tensor:
        return torch.exp(lm.clamp(-clamp_log_m, clamp_log_m))

    # Build expert lookup only when we have `experts.*` keys in this layer.
    expert_pk_map = getattr(layer, '_bcq_heal_expert_map', None)
    for k, lm in layer_log_m.items():
        if k.startswith('experts.'):
            assert expert_pk_map is not None and k in expert_pk_map, (
                f'layer missing _bcq_heal_expert_map for {k}'
            )
            proj = k.split('.')[1]
            m = _mult(lm)
            for r, e in enumerate(expert_pk_map[k]):
                exp_m[proj][int(e)] = m[r]
        else:
            mname, _, _pname = k.rpartition('.')
            mod = layer.get_submodule(mname)
            m = _mult(lm).squeeze(0)  # [R]

            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor, mult: torch.Tensor = m) -> torch.Tensor:
                return (out.float() * mult.to(out.device)).to(out.dtype)

            trunk_hooks.append(mod.register_forward_hook(_hook))

    ex_patched = False
    if exp_m['gate_up'] or exp_m['down']:
        ex = layer.mlp.experts
        ex_patched = True

        def fwd(hidden: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden)
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
            tok_all = order // top_k_index.shape[1]
            kpos_all = order % top_k_index.shape[1]
            start = 0
            gu_map = exp_m['gate_up']
            dn_map = exp_m['down']
            for e, n in enumerate(counts):
                if n == 0:
                    continue
                tok, kp = tok_all[start:start + n], kpos_all[start:start + n]
                start += n
                x = hidden[tok]
                gu = F.linear(x, ex.gate_up_proj[e])
                if e in gu_map:
                    gu = (gu.float() * gu_map[e].to(gu.device)).to(gu.dtype)
                g, u = gu.chunk(2, dim=-1)
                a = ex.act_fn(g) * u
                dn = F.linear(a, ex.down_proj[e])
                if e in dn_map:
                    dn = (dn.float() * dn_map[e].to(dn.device)).to(dn.dtype)
                w = top_k_weights[tok, kp]
                out = out.index_add(0, tok, (dn * w[:, None]).to(out.dtype))
            return out

        ex.forward = fwd

    def detach() -> None:
        for hk in trunk_hooks:
            hk.remove()
        if ex_patched:
            layer.mlp.experts.__dict__.pop('forward', None)

    return detach


def build_expert_index_map(pk: dict[str, Any]) -> dict[str, list[int]]:
    return {k: list(v['experts']) for k, v in pk.items() if k.startswith('experts.') and isinstance(v, dict)}


# ======================================================================================
# Layer-streamed adapter for Qwen4-35B-A3B (`LM` + `qdir`)
# ======================================================================================

class Qwen4QdirAdapter:
    """Streams 1 quantized Qwen4 decoder layer at a time from `qdir` onto GPU for RTX 3080 10 GB.

    `lm_head` is kept on CPU while decoder layers stream and moved to GPU only during the head step,
    so `lm_head` and decoder layer weights NEVER coexist in VRAM.
    """

    def __init__(
        self,
        src: str,
        qdir: str,
        *,
        dev: str = 'cuda',
        expert_scales: str = 'u8',
        trunk_scales: str = 'fp16',
        cache_nonquant_cpu: bool = True,
    ):
        import bcq_quant as Q  # noqa: E402
        from bcq_eval6 import apply_q  # noqa: E402

        self.Q = Q
        self.apply_q = apply_q
        self.qdir = qdir
        self.dev = torch.device(dev)
        self.expert_scales = expert_scales
        self.trunk_scales = trunk_scales
        self.lm = Q.LM(src, dev=str(self.dev))
        self.n_layers = int(self.lm.n_layers)
        self.dtype = Q.DT
        self._nonquant_cache: dict[int, dict[str, torch.Tensor]] = {}
        self._cache_nonquant = cache_nonquant_cpu
        self._head_cpu: torch.Tensor | None = None
        self._head_dev: torch.Tensor | None = None
        self._layer_meta_cache: dict[int, tuple[list[str], dict[str, tuple[int, ...]]]] = {}

    def _load_raw_layer(self, L: int, pk: dict[str, Any]) -> nn.Module:
        """Load layer `L`, caching small non-quantized buffers on CPU to skip re-reading BF16 experts."""
        lm = self.lm
        prefix = f'{self.Q.PFX}layers.{L}.'
        if self._cache_nonquant and L not in self._nonquant_cache:
            # Skip quantized 2D+ weights (replaced by `pk`); keep norms/conv1d/rotary/etc. on CPU.
            skip_subs = set(k for k in pk if not k.startswith(('cb_', 'experts.')) and k != 'norms')
            host: dict[str, torch.Tensor] = {}
            for name in lm.map:
                if not name.startswith(prefix) or re.search(r'\.shard_\d+\.weight$', name):
                    continue
                sub = name[len(prefix):]
                if sub in skip_subs or sub in ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj'):
                    continue
                t = lm.get(name, 'cpu')
                host[sub] = t.to(self.dtype) if t.is_floating_point() else t
            self._nonquant_cache[L] = host

        if self._cache_nonquant and L in self._nonquant_cache:
            layer = lm.model.layers[L]
            overrides = dict(self._nonquant_cache[L])
            # Placeholder meta tensors will be overwritten immediately by apply_q.
            # Load module skipping absent expert/quantized keys by populating them from pk directly.
            for sub, t in overrides.items():
                mname, _, pname = sub.rpartition('.')
                m = layer.get_submodule(mname) if mname else layer
                if pname in m._buffers:
                    m._buffers[pname] = t.to(self.dev)
                else:
                    m._parameters[pname] = nn.Parameter(t.to(self.dev), requires_grad=False)
            # Ensure PLE ngram mmap embeddings are attached once.
            shards = sorted(
                (n for n in lm.map if n.startswith(prefix) and re.search(r'\.shard_\d+\.weight$', n)),
                key=lambda n: int(re.search(r'shard_(\d+)', n).group(1)),
            )
            if shards:
                mname = shards[0][len(prefix):].rsplit('.shard_', 1)[0]
                parent, _, attr = mname.rpartition('.')
                pm = layer.get_submodule(parent)
                if not isinstance(getattr(pm, attr, None), self.Q.MmapEmbedding):
                    setattr(pm, attr, self.Q.MmapEmbedding([lm.mmap(n) for n in shards]))
            # Materialize quantized tensors directly from pk (never reads BF16 experts from safetensors!).
            cbs = {k: v.to(self.dev).float() for k, v in pk.items() if k.startswith('cb_') and v is not None}
            # Experts
            ex = layer.mlp.experts
            E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
            for proj, shape in (('gate_up', (E, I * 2, Hd)), ('down', (E, Hd, I))):
                W_full = torch.empty(shape, dtype=self.dtype, device=self.dev)
                for k, p in pk.items():
                    if k.startswith(f'experts.{proj}.'):
                        codec = k.split('.')[2]
                        Wq = self.Q.QT(p, self.dev, cbs.get(f'cb_{proj}_{codec}'), trainable=False)()
                        W_full[torch.tensor(p['experts'], device=self.dev)] = Wq.to(self.dtype)
                self.Q.set_param(ex, proj + '_proj', W_full)
            # Trunk & norms
            for k, p in pk.items():
                if k.startswith(('cb_', 'experts.')):
                    continue
                if k == 'norms':
                    for n, v in p.items():
                        mod = layer.get_submodule(n.rpartition('.')[0])
                        self.Q.set_param(mod, n.rpartition('.')[2], v.to(self.dev, mod.weight.dtype))
                    continue
                mname, _, pname = k.rpartition('.')
                mod = layer.get_submodule(mname)
                Wq = self.Q.QT(p, self.dev, trainable=False)()[0]
                self.Q.set_param(mod, pname, Wq.reshape(p['meta']['shape'][1:]).to(self.dtype))
            for m in layer.modules():
                for b, v in list(m._buffers.items()):
                    if v is not None and v.device.type != 'meta':
                        m._buffers[b] = v.to(self.dev)
            return layer

        layer = lm.load_layer(L)
        self.apply_q(layer, pk, {'experts', 'trunk'}, self.dev, None, L)
        return layer

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm.embed_ids(ids.to(self.lm.embed.device))

    def load_layer_pk(self, L: int) -> dict[str, Any]:
        return torch.load(f'{self.qdir}/layer{L:02d}.pt', map_location='cpu')

    def load_layer(
        self,
        L: int,
        layer_log_m: dict[str, torch.Tensor] | None = None,
        *,
        rounded: bool = False,
        clamp_log_m: float = 0.25,
    ) -> tuple[nn.Module, dict[str, Any]]:
        self.unload_head()
        pk = self.load_layer_pk(L)
        if rounded and layer_log_m:
            pk = apply_log_m_to_layer_pk(
                pk,
                layer_log_m,
                expert_scales=self.expert_scales,
                trunk_scales=self.trunk_scales,
                clamp_log_m=clamp_log_m,
            )
        layer = self._load_raw_layer(L, pk)
        for p in layer.parameters():
            p.requires_grad_(False)
        layer._bcq_heal_expert_map = build_expert_index_map(pk)
        return layer, pk

    def run_layer(self, layer: nn.Module, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.lm.run_layer(layer, h, ids.to(self.dev))

    def unload_layer(self, L: int) -> None:
        layer = self.lm.model.layers[L]
        if hasattr(layer, '_bcq_heal_expert_map'):
            delattr(layer, '_bcq_heal_expert_map')
        self.lm.unload_layer(L)

    def load_head(self) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        if self._head_cpu is None:
            hp = torch.load(f'{self.qdir}/head.pt', map_location='cpu')['lm_head']
            # Dequantize on CPU: codes.long() of 248K x 2048 is 3.8 GiB.
            self._head_cpu = self.Q.QT(hp, 'cpu', trainable=False)()[0].to(self.dtype).contiguous()
        if self._head_dev is None:
            self._head_dev = self._head_cpu.to(self.dev)
        self.lm.model.hyper_connection_mixer.to(self.dev)
        for p in self.lm.model.hyper_connection_mixer.parameters():
            p.requires_grad_(False)
        return self._head_dev, self.lm.model.hyper_connection_mixer

    def unload_head(self) -> None:
        if self._head_dev is not None:
            del self._head_dev
            self._head_dev = None
            if self.dev.type == 'cuda':
                torch.cuda.empty_cache()

    def init_log_m(self, targets: str) -> list[dict[str, torch.Tensor]]:
        params: list[dict[str, torch.Tensor]] = []
        for L in range(self.n_layers):
            pk = self.load_layer_pk(L)
            tkeys = select_target_keys(pk, targets)
            params.append(make_layer_log_m_template(pk, tkeys))
            del pk
        return params

    def copy_extra_files(self, out_dir: str) -> None:
        hp = os.path.join(self.qdir, 'head.pt')
        if os.path.exists(hp):
            shutil.copy2(hp, os.path.join(out_dir, 'head.pt'))


# ======================================================================================
# Exact layer-streamed gradient-checkpointed forward + backward & evaluation
# ======================================================================================

def _clone_log_m(log_m_all: list[dict[str, torch.Tensor]], alpha: float = 1.0) -> list[dict[str, torch.Tensor]]:
    return [
        {k: (v.detach().float().cpu().clone() * float(alpha)) for k, v in layer_d.items()}
        for layer_d in log_m_all
    ]


def _sum_abs_stats(log_m_all: list[dict[str, torch.Tensor]], clamp_log_m: float) -> dict[str, float]:
    vals = [
        (v.detach().float().clamp(-clamp_log_m, clamp_log_m).exp() - 1.0).abs().reshape(-1)
        for layer_d in log_m_all
        for v in layer_d.values()
        if v.numel() > 0
    ]
    if not vals:
        return {'n_params': 0, 'mean_abs_delta': 0.0, 'max_abs_delta': 0.0, 'p99_abs_delta': 0.0}
    cat = torch.cat(vals)
    return {
        'n_params': int(cat.numel()),
        'mean_abs_delta': round(float(cat.mean().item()), 6),
        'max_abs_delta': round(float(cat.max().item()), 6),
        'p99_abs_delta': round(float(cat.quantile(0.99).item()), 6),
    }


def forward_backward_microbatch(
    adapter: Any,
    log_m_all: list[dict[str, torch.Tensor]],
    ids_mb: torch.Tensor,
    ref_lp_mb: torch.Tensor,
    ref_id_mb: torch.Tensor,
    mask_mb: torch.Tensor | None,
    *,
    total_step_tokens: int | None = None,
    clamp_log_m: float = 0.25,
    logit_chunk: int = 128,
    temperature: float = 1.0,
    boundary_dtype: torch.dtype = torch.float32,
    master_grads: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[float, int, list[dict[str, torch.Tensor]]]:
    """Exact layer-streamed gradient-checkpointed forward + backward for one microbatch.

    Returns `(kl_sum, n_scored_tokens, grads_per_layer)`.
    If `master_grads` is supplied, gradients are accumulated directly into it (CPU FP32).
    """
    dev = adapter.dev
    n_layers = adapter.n_layers
    pin = dev.type == 'cuda'
    if master_grads is None:
        master_grads = [
            {k: torch.zeros_like(v, dtype=torch.float32, device='cpu') for k, v in layer_d.items()}
            for layer_d in log_m_all
        ]

    # ---- Forward pass (no_grad, 1 layer on GPU at a time, save only boundaries on CPU) ----
    boundaries: list[torch.Tensor | None] = [None] * n_layers
    with torch.no_grad():
        h = adapter.embed_ids(ids_mb)
        for L in range(n_layers):
            b = h.detach().to('cpu', dtype=boundary_dtype).contiguous()
            if pin:
                b = b.pin_memory()
            boundaries[L] = b

            layer, _pk = adapter.load_layer(L, None, rounded=False, clamp_log_m=clamp_log_m)
            lm_dev = {k: v.detach().to(dev, dtype=torch.float32) for k, v in log_m_all[L].items()}
            detach_hooks = attach_row_scales(layer, lm_dev, clamp_log_m=clamp_log_m)
            try:
                h = adapter.run_layer(layer, h, ids_mb)
            finally:
                detach_hooks()
                adapter.unload_layer(L)
        h_final = h.detach()

    # ---- Head step: chunked analytic forward KL gradient (no decoder layer on GPU) ----
    head_weight, mixer_fn = adapter.load_head()
    try:
        g_h, kl_sum, n_tok = chunked_sparse_kl_head_grad(
            h_final,
            head_weight,
            ref_lp_mb,
            ref_id_mb,
            mixer_fn=mixer_fn,
            score_mask=mask_mb,
            total_step_tokens=total_step_tokens,
            logit_chunk=logit_chunk,
            temperature=temperature,
            sign=1.0,
        )
    finally:
        adapter.unload_head()
    del h_final

    if g_h is None or n_tok == 0:
        return 0.0, 0, master_grads

    # ---- Backward pass (L-1 down to 0, recompute 1 layer with autograd) ----
    for L in range(n_layers - 1, -1, -1):
        b = boundaries[L]
        assert b is not None
        boundaries[L] = None
        h_in = b.to(dev, dtype=adapter.dtype).detach().requires_grad_(True)

        layer, _pk = adapter.load_layer(L, None, rounded=False, clamp_log_m=clamp_log_m)
        lm_leaves = {
            k: v.detach().to(dev, dtype=torch.float32).requires_grad_(True)
            for k, v in log_m_all[L].items()
        }
        detach_hooks = attach_row_scales(layer, lm_leaves, clamp_log_m=clamp_log_m)
        try:
            h_out = adapter.run_layer(layer, h_in, ids_mb)
            torch.autograd.backward(h_out, g_h.to(h_out.dtype))
            for k, leaf in lm_leaves.items():
                if leaf.grad is not None:
                    master_grads[L][k].add_(leaf.grad.detach().cpu().float())
            g_h = h_in.grad.detach() if h_in.grad is not None else None
        finally:
            detach_hooks()
            del h_in, h_out, lm_leaves
            adapter.unload_layer(L)
        if g_h is None:
            break

    return kl_sum, n_tok, master_grads


def evaluate_kl_rounded(
    adapter: Any,
    dataset: dict[str, torch.Tensor],
    log_m_all: list[dict[str, torch.Tensor]] | None,
    *,
    eval_bs: int = 1,
    logit_chunk: int = 128,
    clamp_log_m: float = 0.25,
    temperature: float = 1.0,
) -> float:
    """Evaluate exact forward KL using actual rounded `u8`/`f16` scales (no output-scale shortcut!)."""
    ids = dataset['ids']
    lp = dataset['lp']
    rid = dataset['id']
    mask = dataset['mask']
    n_rows = int(ids.shape[0])
    dev = adapter.dev

    with torch.no_grad():
        # Stream all rows layer-by-layer so each layer is loaded ONCE per evaluation.
        h_list = [adapter.embed_ids(ids[r:r + 1]).cpu() for r in range(n_rows)]
        for L in range(adapter.n_layers):
            lm_L = None if log_m_all is None else log_m_all[L]
            layer, _pk = adapter.load_layer(L, lm_L, rounded=bool(lm_L), clamp_log_m=clamp_log_m)
            try:
                new_h: list[torch.Tensor] = []
                for b0 in range(0, n_rows, eval_bs):
                    b1 = min(n_rows, b0 + eval_bs)
                    hb = torch.cat(h_list[b0:b1], dim=0).to(dev)
                    yb = adapter.run_layer(layer, hb, ids[b0:b1])
                    new_h.extend(list(yb.detach().cpu().split(1, dim=0)))
                h_list = new_h
            finally:
                adapter.unload_layer(L)

        head_weight, mixer_fn = adapter.load_head()
        kl_sum = 0.0
        n_tok = 0
        try:
            hw = head_weight.to(dev).float()
            for r in range(n_rows):
                mr = mask[r].bool()
                act = mr.nonzero(as_tuple=False).squeeze(-1)
                if act.numel() == 0:
                    continue
                hr = h_list[r].to(dev)
                xr = mixer_fn(hr)[0] if mixer_fn is not None else hr[0]
                for c0 in range(0, act.numel(), logit_chunk):
                    idx = act[c0:c0 + logit_chunk].to(dev)
                    lg = F.linear(xr[idx].float(), hw)
                    kl = sparse_forward_kl(
                        lg,
                        lp[r][idx.cpu()].to(dev),
                        rid[r][idx.cpu()].to(dev),
                        temperature=temperature,
                    )
                    kl_sum += float(kl.sum().item())
                    n_tok += int(idx.numel())
        finally:
            adapter.unload_head()
    return kl_sum / max(1, n_tok)


def emit_healed_qdir(
    adapter: Qwen4QdirAdapter,
    out_dir: str,
    log_m_all: list[dict[str, torch.Tensor]],
    *,
    clamp_log_m: float = 0.25,
) -> dict[str, Any]:
    """Emit a brand-new healed `qdir` atomically, verifying +0 B scale invariants on every layer."""
    src_abs = os.path.abspath(adapter.qdir)
    out_abs = os.path.abspath(out_dir)
    if src_abs == out_abs:
        raise ValueError(f'refusing to overwrite baseline qdir in place: {out_dir}')
    os.makedirs(out_abs, exist_ok=True)
    tot_changed_tensors = 0
    tot_changed_rows = 0
    max_srow_ratio = 1.0
    for L in range(adapter.n_layers):
        pk_orig = adapter.load_layer_pk(L)
        pk_new = apply_log_m_to_layer_pk(
            pk_orig,
            log_m_all[L],
            expert_scales=adapter.expert_scales,
            trunk_scales=adapter.trunk_scales,
            clamp_log_m=clamp_log_m,
        )
        inv = verify_scale_invariants(
            pk_orig,
            pk_new,
            expert_scales=adapter.expert_scales,
            trunk_scales=adapter.trunk_scales,
        )
        tot_changed_tensors += inv['changed_tensors']
        tot_changed_rows += inv['changed_rows']
        max_srow_ratio = max(max_srow_ratio, inv['max_srow_ratio'])
        dst = os.path.join(out_abs, f'layer{L:02d}.pt')
        tmp = dst + '.tmp'
        torch.save(pk_new, tmp)
        os.replace(tmp, dst)
        del pk_orig, pk_new
    adapter.copy_extra_files(out_abs)
    return {
        'changed_tensors': tot_changed_tensors,
        'changed_rows': tot_changed_rows,
        'max_srow_ratio': round(max_srow_ratio, 6),
    }


# ======================================================================================
# Core FITQ-style healing engine (works on Qwen4QdirAdapter and synthetic CPU adapters)
# ======================================================================================

def heal_model(
    adapter: Any,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    *,
    guard_data: dict[str, torch.Tensor] | None = None,
    targets: str = 'down',
    steps: int = 20,
    batch_rows: int = 2,
    micro_bs: int = 1,
    eval_bs: int = 1,
    eval_every: int = 5,
    lr_max: float = 3e-3,
    lr_min: float = 3e-4,
    warmup_steps: int = 2,
    weight_decay: float = 1e-2,
    clamp_log_m: float = 0.25,
    grad_clip: float = 1.0,
    logit_chunk: int = 128,
    temperature: float = 1.0,
    alpha_candidates: tuple[float, ...] = (1.0, 0.75, 0.5),
    guard_max_regress_pct: float = 0.5,
    min_improve: float = 0.0,
    boundary_dtype: torch.dtype = torch.float32,
    seed: int = 123,
    out_dir: str | None = None,
    emit_fn: Callable[[Any, str, list[dict[str, torch.Tensor]], float], dict[str, Any]] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, torch.Tensor]]]:
    """Run FITQ 2.0-style end-to-end forward-KL row-scale healing with post-f16 rounding & rollback."""
    t0 = time.time()
    rng = random.Random(seed)
    log_m_all = adapter.init_log_m(targets)
    flat_params = [v for layer_d in log_m_all for v in layer_d.values() if v.numel() > 0]
    if not flat_params:
        raise ValueError(f'no target tensors matched targets={targets!r}')
    for p in flat_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(flat_params, lr=lr_max, weight_decay=weight_decay)

    b0_val_kl = evaluate_kl_rounded(
        adapter, val_data, None, eval_bs=eval_bs, logit_chunk=logit_chunk,
        clamp_log_m=clamp_log_m, temperature=temperature,
    )
    b0_guard_kl = (
        evaluate_kl_rounded(
            adapter, guard_data, None, eval_bs=eval_bs, logit_chunk=logit_chunk,
            clamp_log_m=clamp_log_m, temperature=temperature,
        )
        if guard_data is not None else None
    )
    guard_limit = (
        b0_guard_kl * (1.0 + max(0.0, float(guard_max_regress_pct)) / 100.0)
        if b0_guard_kl is not None else None
    )
    if verbose:
        gmsg = f', guard KL {b0_guard_kl:.6f}' if b0_guard_kl is not None else ''
        log(f'heal start: targets={targets} params={sum(p.numel() for p in flat_params)} '
            f'b0 val KL {b0_val_kl:.6f}{gmsg}')

    best_val_kl = b0_val_kl
    best_guard_kl = b0_guard_kl
    best_step = 0
    best_snap = _clone_log_m(log_m_all, 1.0)
    guard_rejected_steps = 0
    trace: list[dict[str, Any]] = []

    n_tr = int(train_data['ids'].shape[0])
    order_pool: list[int] = []
    for step in range(1, steps + 1):
        ts = time.time()
        if warmup_steps > 0 and step <= warmup_steps:
            cur_lr = lr_max * float(step) / float(warmup_steps)
        else:
            rem = max(1, steps - warmup_steps)
            frac = float(step - warmup_steps) / float(rem)
            cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        if len(order_pool) < batch_rows:
            fresh = list(range(n_tr))
            rng.shuffle(fresh)
            order_pool.extend(fresh)
        step_rows = order_pool[:batch_rows]
        order_pool = order_pool[batch_rows:]
        step_toks = int(train_data['mask'][step_rows].sum().item())

        opt.zero_grad(set_to_none=True)
        master_grads = [
            {k: torch.zeros_like(v, dtype=torch.float32, device='cpu') for k, v in layer_d.items()}
            for layer_d in log_m_all
        ]
        tr_kl_sum = 0.0
        tr_toks = 0
        for mb0 in range(0, len(step_rows), micro_bs):
            mb_rows = step_rows[mb0:mb0 + micro_bs]
            kl_s, n_t, _ = forward_backward_microbatch(
                adapter,
                log_m_all,
                train_data['ids'][mb_rows],
                train_data['lp'][mb_rows],
                train_data['id'][mb_rows],
                train_data['mask'][mb_rows],
                total_step_tokens=step_toks,
                clamp_log_m=clamp_log_m,
                logit_chunk=logit_chunk,
                temperature=temperature,
                boundary_dtype=boundary_dtype,
                master_grads=master_grads,
            )
            tr_kl_sum += kl_s
            tr_toks += n_t

        for L, layer_d in enumerate(log_m_all):
            for k, p in layer_d.items():
                if p.numel() > 0:
                    p.grad = master_grads[L][k]

        grad_norm = float(torch.nn.utils.clip_grad_norm_(flat_params, grad_clip).item()) if grad_clip > 0 else 0.0
        opt.step()
        with torch.no_grad():
            for p in flat_params:
                p.clamp_(-clamp_log_m, clamp_log_m)

        rec: dict[str, Any] = {
            'step': step,
            'lr': round(cur_lr, 8),
            'train_kl': round(tr_kl_sum / max(1, tr_toks), 6),
            'grad_norm': round(grad_norm, 6),
            'sec': round(time.time() - ts, 2),
        }

        if step % eval_every == 0 or step == steps:
            v_kl = evaluate_kl_rounded(
                adapter, val_data, log_m_all, eval_bs=eval_bs, logit_chunk=logit_chunk,
                clamp_log_m=clamp_log_m, temperature=temperature,
            )
            g_kl = (
                evaluate_kl_rounded(
                    adapter, guard_data, log_m_all, eval_bs=eval_bs, logit_chunk=logit_chunk,
                    clamp_log_m=clamp_log_m, temperature=temperature,
                )
                if guard_data is not None else None
            )
            g_ok = True if (g_kl is None or guard_limit is None) else (g_kl <= guard_limit + 1e-12)
            rec['val_kl_rounded'] = round(v_kl, 6)
            if g_kl is not None:
                rec['guard_kl_rounded'] = round(g_kl, 6)
                rec['guard_ok'] = bool(g_ok)
            if v_kl < best_val_kl - 1e-9 and g_ok:
                best_val_kl = v_kl
                best_guard_kl = g_kl
                best_step = step
                best_snap = _clone_log_m(log_m_all, 1.0)
                rec['best'] = True
            elif v_kl < best_val_kl - 1e-9 and not g_ok:
                guard_rejected_steps += 1
            if verbose:
                gm = f' guard={g_kl:.6f}({"ok" if g_ok else "REJ"})' if g_kl is not None else ''
                log(f'  step {step}/{steps}: train={rec["train_kl"]:.6f} val_rounded={v_kl:.6f}{gm} '
                    f'gn={grad_norm:.4f} ({rec["sec"]:.1f}s)')
        trace.append(rec)

    # FITQ alpha damping sweep on rounded f16/u8 scales.
    best_alpha = 1.0 if best_step > 0 else 0.0
    alpha_sweep: dict[str, dict[str, Any]] = {}
    if best_step > 0:
        for alpha in alpha_candidates:
            a_f = float(alpha)
            if abs(a_f - 1.0) < 1e-9:
                entry: dict[str, Any] = {
                    'val_kl': round(best_val_kl, 6),
                    'delta_pct': round(100.0 * (best_val_kl - b0_val_kl) / max(1e-12, b0_val_kl), 3),
                    'reused': True,
                }
                if best_guard_kl is not None:
                    entry['guard_kl'] = round(best_guard_kl, 6)
                    entry['guard_ok'] = True
                alpha_sweep['1.0'] = entry
                continue
            cand = _clone_log_m(best_snap, a_f)
            a_kl = evaluate_kl_rounded(
                adapter, val_data, cand, eval_bs=eval_bs, logit_chunk=logit_chunk,
                clamp_log_m=clamp_log_m, temperature=temperature,
            )
            g_a_kl = (
                evaluate_kl_rounded(
                    adapter, guard_data, cand, eval_bs=eval_bs, logit_chunk=logit_chunk,
                    clamp_log_m=clamp_log_m, temperature=temperature,
                )
                if guard_data is not None else None
            )
            g_a_ok = True if (g_a_kl is None or guard_limit is None) else (g_a_kl <= guard_limit + 1e-12)
            entry = {
                'val_kl': round(a_kl, 6),
                'delta_pct': round(100.0 * (a_kl - b0_val_kl) / max(1e-12, b0_val_kl), 3),
            }
            if g_a_kl is not None:
                entry['guard_kl'] = round(g_a_kl, 6)
                entry['guard_ok'] = bool(g_a_ok)
            alpha_sweep[str(alpha)] = entry
            if a_kl < best_val_kl and g_a_ok:
                best_val_kl = a_kl
                best_guard_kl = g_a_kl
                best_alpha = a_f

    improved = (best_step > 0) and (best_val_kl < b0_val_kl - float(min_improve))
    final_log_m = _clone_log_m(best_snap, best_alpha) if improved else _clone_log_m(log_m_all, 0.0)
    rolled_back = not improved

    emit_stats: dict[str, Any] | None = None
    emitted = False
    if improved and out_dir is not None:
        if emit_fn is not None:
            emit_stats = emit_fn(adapter, out_dir, final_log_m, clamp_log_m)
        elif hasattr(adapter, 'qdir'):
            emit_stats = emit_healed_qdir(adapter, out_dir, final_log_m, clamp_log_m=clamp_log_m)
        emitted = emit_stats is not None

    report: dict[str, Any] = {
        'ok': bool(improved),
        'rolled_back': bool(rolled_back),
        'emitted': bool(emitted),
        'targets': targets,
        'steps_run': steps,
        'best_step': best_step if improved else 0,
        'best_alpha': best_alpha if improved else 0.0,
        'b0_val_kl': round(b0_val_kl, 6),
        'best_val_kl': round(best_val_kl if improved else b0_val_kl, 6),
        'val_kl_delta_pct': round(
            100.0 * ((best_val_kl if improved else b0_val_kl) - b0_val_kl) / max(1e-12, b0_val_kl), 3
        ),
        'alpha_sweep': alpha_sweep,
        'drift': _sum_abs_stats(final_log_m, clamp_log_m),
        'guard_rejected_steps': guard_rejected_steps,
        'elapsed_s': round(time.time() - t0, 2),
        'emit_stats': emit_stats,
        'trace': trace,
    }
    if b0_guard_kl is not None:
        report['guard_b0_kl'] = round(b0_guard_kl, 6)
        report['guard_best_kl'] = round(best_guard_kl if (improved and best_guard_kl is not None) else b0_guard_kl, 6)
        report['guard_max_regress_pct'] = float(guard_max_regress_pct)
        report['guard_rejected'] = bool(rolled_back and guard_rejected_steps > 0)

    if out_dir is not None and (emitted or os.path.isdir(out_dir)):
        os.makedirs(out_dir, exist_ok=True)
        rpath = os.path.join(out_dir, 'heal_report.json')
        tmp = rpath + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(report, f, indent=2)
        os.replace(tmp, rpath)
    if verbose:
        status = 'EMITTED' if emitted else ('KEEP_MEM' if improved else 'ROLLBACK')
        log(f'heal done [{status}]: val KL {b0_val_kl:.6f} -> {report["best_val_kl"]:.6f} '
            f'({report["val_kl_delta_pct"]:+.3f}%, best_step={report["best_step"]}, alpha={report["best_alpha"]})')
    return report, final_log_m


# ======================================================================================
# Peak VRAM & host RAM budget calculator for Qwen4-35B-A3B on RTX 3080 10 GB
# ======================================================================================

def estimate_qwen4_vram_budget(
    *,
    n_layers: int = 40,
    hidden_size: int = 2048,
    hc_count: int = 4,
    num_experts: int = 256,
    moe_intermediate: int = 512,
    vocab_size: int = 248320,
    seq_len: int = 512,
    micro_bs: int = 1,
    logit_chunk: int = 128,
    targets: str = 'down',
    dtype_bytes: int = 4,
    boundary_bytes: int = 4,
) -> dict[str, Any]:
    """Compute analytical peak-VRAM and host-RAM budget for 40-layer Qwen4-35B-A3B."""
    gib = float(1 << 30)
    mib = float(1 << 20)

    # Single decoder layer resident weights (never >1 layer on GPU).
    gu_elems = num_experts * (2 * moe_intermediate) * hidden_size
    dn_elems = num_experts * hidden_size * moe_intermediate
    expert_w_bytes = (gu_elems + dn_elems) * dtype_bytes
    trunk_w_bytes = int(130_000_000 * dtype_bytes)  # attn/GDN/shared_expert/HC/PLE proj ~130M params/layer
    one_layer_w_bytes = expert_w_bytes + trunk_w_bytes

    # Single-layer activations during recomputed backward (codes/weights frozen: NO weight grads!).
    # Top-8 routed tokens per position: 8 * B * T tokens total across active experts.
    routed_toks = 8 * micro_bs * seq_len
    layer_act_bytes = (
        micro_bs * seq_len * hc_count * hidden_size * dtype_bytes * 6   # HC residual + attention/GDN scratch
        + routed_toks * hidden_size * dtype_bytes * 2                   # expert inputs + down grads
        + routed_toks * (2 * moe_intermediate) * dtype_bytes * 2        # gate_up + SiLU acts
    )

    # Per-layer trainable log_m on GPU.
    if targets == 'down':
        p_per_layer = num_experts * hidden_size
    elif targets == 'experts':
        p_per_layer = num_experts * (hidden_size + 2 * moe_intermediate)
    elif targets == 'trunk_out':
        p_per_layer = 3 * hidden_size
    else:
        p_per_layer = num_experts * (hidden_size + 2 * moe_intermediate) + 12 * hidden_size
    gpu_log_m_bytes = p_per_layer * 4 * 2  # leaf + grad

    # Head phase (no decoder layer resident on GPU).
    head_w_bytes = vocab_size * hidden_size * dtype_bytes
    logit_chunk_bytes = logit_chunk * vocab_size * 4 * 4  # logits, lq, q, grad_z in fp32
    head_phase_bytes = head_w_bytes + logit_chunk_bytes

    layer_phase_bytes = one_layer_w_bytes + layer_act_bytes + gpu_log_m_bytes
    cuda_overhead_bytes = int(0.45 * gib)  # CUDA context + cuBLAS workspace
    peak_vram_bytes = max(layer_phase_bytes, head_phase_bytes) + cuda_overhead_bytes

    # Host RAM (CPU).
    total_params = n_layers * p_per_layer
    cpu_master_adam_bytes = total_params * 4 * 4  # param + grad + m + v
    cpu_boundaries_bytes = n_layers * micro_bs * seq_len * hc_count * hidden_size * boundary_bytes
    cpu_one_qdir_layer_bytes = int(500 * mib)
    cpu_head_bytes = vocab_size * hidden_size * dtype_bytes
    cpu_total_bytes = cpu_master_adam_bytes + cpu_boundaries_bytes + cpu_one_qdir_layer_bytes + cpu_head_bytes

    return {
        'config': {
            'n_layers': n_layers, 'targets': targets, 'dtype_bytes': dtype_bytes,
            'boundary_bytes': boundary_bytes, 'micro_bs': micro_bs, 'seq_len': seq_len,
            'logit_chunk': logit_chunk,
        },
        'gpu_one_layer_weights_gib': round(one_layer_w_bytes / gib, 3),
        'gpu_one_layer_acts_gib': round(layer_act_bytes / gib, 3),
        'gpu_one_layer_log_m_mib': round(gpu_log_m_bytes / mib, 2),
        'gpu_layer_phase_gib': round(layer_phase_bytes / gib, 3),
        'gpu_head_weights_gib': round(head_w_bytes / gib, 3),
        'gpu_logit_chunk_gib': round(logit_chunk_bytes / gib, 3),
        'gpu_head_phase_gib': round(head_phase_bytes / gib, 3),
        'gpu_cuda_overhead_gib': round(cuda_overhead_bytes / gib, 3),
        'gpu_peak_vram_gib': round(peak_vram_bytes / gib, 3),
        'fits_10gb_rtx3080': peak_vram_bytes <= 9.5 * gib,
        'cpu_total_params': int(total_params),
        'cpu_master_plus_adam_mib': round(cpu_master_adam_bytes / mib, 1),
        'cpu_boundaries_mib': round(cpu_boundaries_bytes / mib, 1),
        'cpu_head_gib': round(cpu_head_bytes / gib, 3),
        'cpu_working_set_gib': round(cpu_total_bytes / gib, 3),
        'fits_32gb_ram': cpu_total_bytes <= 24.0 * gib,
    }


# ======================================================================================
# Helper subcommand: build-teacher (layer-streamed BF16 top-K teacher cache .pt)
# ======================================================================================

def cmd_build_teacher(a: argparse.Namespace) -> None:
    import bcq_quant as Q  # noqa: E402

    src_data = torch.load(a.input, map_location='cpu')
    if isinstance(src_data, dict):
        ids = src_data[a.key].long()
    else:
        ids = src_data.long()
    if a.max_rows is not None:
        ids = ids[:a.max_rows]
    if a.seq is not None and a.seq < ids.shape[1]:
        ids = ids[:, :a.seq]
    n_rows, seq_len = ids.shape
    log(f'build-teacher: {n_rows} x {seq_len}, topk={a.topk}, out={a.out}')

    lm = Q.LM(a.src, dev=a.dev)
    h_list = [lm.embed_ids(ids[r:r + 1]).cpu() for r in range(n_rows)]
    with torch.no_grad():
        for L in range(lm.n_layers):
            t0 = time.time()
            layer = lm.load_layer(L)
            new_h: list[torch.Tensor] = []
            for b0 in range(0, n_rows, a.bs):
                b1 = min(n_rows, b0 + a.bs)
                hb = torch.cat(h_list[b0:b1], dim=0).to(lm.dev)
                yb = lm.run_layer(layer, hb, ids[b0:b1].to(lm.dev))
                new_h.extend(list(yb.detach().cpu().split(1, dim=0)))
            h_list = new_h
            lm.unload_layer(L)
            log(f'  teacher layer {L}: {time.time() - t0:.1f}s')

        lp_out = torch.empty((n_rows, seq_len, a.topk), dtype=torch.float32)
        id_out = torch.empty((n_rows, seq_len, a.topk), dtype=torch.int32)
        head = lm.head()
        for r in range(n_rows):
            hr = h_list[r].to(lm.dev)
            xr = lm.model.hyper_connection_mixer(hr)[0]
            for c0 in range(0, seq_len, a.rows):
                c1 = min(seq_len, c0 + a.rows)
                lg = F.linear(xr[c0:c1].float(), head.float())
                lp = torch.log_softmax(lg, dim=-1)
                v, i = lp.topk(a.topk, dim=-1)
                lp_out[r, c0:c1] = v.cpu()
                id_out[r, c0:c1] = i.int().cpu()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + '.tmp'
    torch.save(
        {
            'ids': ids,
            'lp': lp_out,
            'id': id_out,
            'mask': torch.ones((n_rows, seq_len), dtype=torch.bool),
        },
        tmp,
    )
    os.replace(tmp, a.out)
    log(f'build-teacher done: wrote {a.out}')


# ======================================================================================
# CLI wiring (standalone and optional `bcq_quant.py heal` subcommand)
# ======================================================================================

def add_heal_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--qdir', required=True, help='baseline q_<tag> directory (read-only)')
    p.add_argument('--out', required=True, help='NEW output directory for healed qdir (never overwritten in place)')
    p.add_argument('--teacher', default=None, help='cached top-K teacher .pt ({ids, lp, id, mask})')
    p.add_argument('--tokens', default=None, help='BCQTOK1 tokens file (e.g. eval6.tokens.bin)')
    p.add_argument('--ref', default=None, help='BCQREF1 ref file (eval6.ref.bin) or ref_top64.pt')
    p.add_argument('--corpus', default=None, help='corpus.pt (paired with ref_top64.pt)')
    p.add_argument('--val-teacher', default=None, help='optional separate held-out validation teacher .pt')
    p.add_argument('--guard-teacher', default=None, help='optional separate guard teacher .pt')
    p.add_argument('--val-rows', type=int, default=8)
    p.add_argument('--guard-rows', type=int, default=0)
    p.add_argument('--topk', type=int, default=64, help='truncate teacher top-K entries (default 64)')
    p.add_argument('--targets', choices=TARGET_MODES, default='down')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--batch-rows', type=int, default=2)
    p.add_argument('--micro-bs', type=int, default=1)
    p.add_argument('--eval-bs', type=int, default=1)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--lr-max', type=float, default=3e-3)
    p.add_argument('--lr-min', type=float, default=3e-4)
    p.add_argument('--warmup-steps', type=int, default=2)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--clamp-log-m', type=float, default=0.25)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--logit-chunk', type=int, default=128)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--alpha-candidates', default='1.0,0.75,0.5')
    p.add_argument('--guard-max-regress-pct', type=float, default=0.5)
    p.add_argument('--min-improve', type=float, default=0.0)
    p.add_argument('--boundary-dtype', choices=('float32', 'bfloat16', 'float16'), default='float32')
    p.add_argument('--expert-scales', choices=('u8', 'fp16'), default='u8')
    p.add_argument('--trunk-scales', choices=('fp16', 'u8'), default='fp16')
    p.add_argument('--dev', default='cuda')
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--no-cache-nonquant', action='store_true')


def cmd_heal(a: argparse.Namespace) -> None:
    if os.path.abspath(a.qdir) == os.path.abspath(a.out):
        raise SystemExit(f'refusing to overwrite baseline qdir in place: {a.out}')
    ds = load_teacher_dataset(
        cache_path=a.teacher,
        tokens_path=a.tokens,
        ref_path=a.ref,
        corpus_path=a.corpus,
        topk=a.topk,
    )
    if a.val_teacher is not None:
        train_data = ds
        val_data = load_teacher_dataset(cache_path=a.val_teacher, topk=a.topk)
        guard_data = (
            load_teacher_dataset(cache_path=a.guard_teacher, topk=a.topk)
            if a.guard_teacher is not None else None
        )
    else:
        train_data, val_data, guard_data = split_dataset(ds, a.val_rows, a.guard_rows, seed=a.seed)
        if a.guard_teacher is not None:
            guard_data = load_teacher_dataset(cache_path=a.guard_teacher, topk=a.topk)

    adapter = Qwen4QdirAdapter(
        a.src,
        a.qdir,
        dev=a.dev,
        expert_scales=a.expert_scales,
        trunk_scales=a.trunk_scales,
        cache_nonquant_cpu=not a.no_cache_nonquant,
    )
    alphas = tuple(float(x) for x in a.alpha_candidates.split(',') if x.strip())
    bdtype = getattr(torch, a.boundary_dtype)
    heal_model(
        adapter,
        train_data,
        val_data,
        guard_data=guard_data,
        targets=a.targets,
        steps=a.steps,
        batch_rows=a.batch_rows,
        micro_bs=a.micro_bs,
        eval_bs=a.eval_bs,
        eval_every=a.eval_every,
        lr_max=a.lr_max,
        lr_min=a.lr_min,
        warmup_steps=a.warmup_steps,
        weight_decay=a.weight_decay,
        clamp_log_m=a.clamp_log_m,
        grad_clip=a.grad_clip,
        logit_chunk=a.logit_chunk,
        temperature=a.temperature,
        alpha_candidates=alphas,
        guard_max_regress_pct=a.guard_max_regress_pct,
        min_improve=a.min_improve,
        boundary_dtype=bdtype,
        seed=a.seed,
        out_dir=a.out,
    )


def cmd_budget(a: argparse.Namespace) -> None:
    b_bytes = {'float32': 4, 'bfloat16': 2, 'float16': 2}[a.boundary_dtype]
    d_bytes = {'float32': 4, 'bfloat16': 2}[a.dtype]
    res = estimate_qwen4_vram_budget(
        seq_len=a.seq,
        micro_bs=a.micro_bs,
        logit_chunk=a.logit_chunk,
        targets=a.targets,
        dtype_bytes=d_bytes,
        boundary_bytes=b_bytes,
    )
    print(json.dumps(res, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)

    hp = sp.add_parser('heal', help='run +0 B forward-KL row-scale healing')
    add_heal_args(hp)

    bt = sp.add_parser('build-teacher', help='build a top-K teacher cache .pt via layer-streamed BF16 LM')
    bt.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    bt.add_argument('--input', required=True, help='token .pt file (e.g. corpus.pt or cal21.pt)')
    bt.add_argument('--key', default='calib', help='dict key inside --input (default calib)')
    bt.add_argument('--out', required=True)
    bt.add_argument('--topk', type=int, default=64)
    bt.add_argument('--max-rows', type=int, default=None)
    bt.add_argument('--seq', type=int, default=None)
    bt.add_argument('--bs', type=int, default=2)
    bt.add_argument('--rows', type=int, default=256)
    bt.add_argument('--dev', default='cuda')

    bp = sp.add_parser('budget', help='print Qwen4-35B-A3B RTX 3080 10 GB VRAM/RAM budget')
    bp.add_argument('--targets', choices=TARGET_MODES, default='down')
    bp.add_argument('--seq', type=int, default=512)
    bp.add_argument('--micro-bs', type=int, default=1)
    bp.add_argument('--logit-chunk', type=int, default=128)
    bp.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    bp.add_argument('--boundary-dtype', choices=('float32', 'bfloat16', 'float16'), default='float32')

    a = p.parse_args(argv)
    if a.cmd == 'heal':
        cmd_heal(a)
    elif a.cmd == 'build-teacher':
        cmd_build_teacher(a)
    elif a.cmd == 'budget':
        cmd_budget(a)


if __name__ == '__main__':
    main()
