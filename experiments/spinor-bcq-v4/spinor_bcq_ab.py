#!/usr/bin/env python3
"""Spinor-BCQ Lab A/B Benchmark on real Qwen4-35B-A3B routed experts (Layer 0 & Layer 3).

Apples-to-apples mirror of bcq-quant/bench/codec_sweep.py:
- Uses ~/bcq/src (BF16 Qwen4-35B-A3B) and ~/bcq/work-cal4a/corpus.pt (calib + held-out eval)
- Samples N experts spread from hot..cold on Layer 0 and Layer 3
- Caches extracted (W, H_calib, X_eval, cnt) to scratch so iterations are instant
- Evaluates strictly on HELD-OUT eval inputs X_eval:
    err = sum_e ||(W_e - Q_e) X_e^T||^2 / sum_e ||W_e X_e^T||^2

Methods compared on pv2 (2.125 bpw) and pv25 (2.625 bpw) for gate_up and down:
  1. base_gptq       : Current BCQ (WHT-32 + fixed gauss_codebook + GPTQ)
  2. base_flip       : Current BCQ + flip_refine (3 passes)
  3. poincare_cb     : [Sec 4] Hessian-weighted Poincare-ball curvature 2D codebook (0 shader change)
  4. larmor_b32      : [Sec 3] Learned 5-stage Axial-Larmor SO(32) butterfly (same 5 wave32 shuffles!)
  5. so32_polar      : [Sec 8.3] Full learned SO(32) via Riemannian polarex retraction (upper bound)
  6. phase_g128      : [Sec 3/5] Per-group 3-bit 2D complex spinor phase R2(phi_g) (+0.023 bpw)
  7. combo_spinor    : Best zero/low-cost combo (larmor_b32 + poincare_cb + flip_refine)
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/trecto/bcq-quant/code')
import bcq_codecs as C  # noqa: E402
from bcq_quant import LM, Streams, advance, layer_seed, log, patch_experts  # noqa: E402

CACHE_PATH = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/qwen4_L0_L3_cache.pt'
OUT_JSON = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/spinor_bcq_ab_results.json'


# ======================================================================================
# Stage 1: Extract & cache Layer 0 and Layer 3 (exact codec_sweep.py protocol)
# ======================================================================================

def extract_layers(src, work, layers=(0, 3), n_exp=16, bs=2, prior=256.0):
    corp = torch.load(f'{work}/corpus.pt', weights_only=False)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    ck_dir = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/ck_spinor_ab'
    lm = LM(src)
    S = Streams(ck_dir, lm, ids, {'calib': 'calib', 'eval': 'eval'})
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    cache = {}
    for L in range(max(layers) + 1):
        layer = lm.load_layer(L)
        if L not in layers:
            with torch.no_grad():
                advance(lm, layer, S, 'calib', ids['calib'], bs)
                advance(lm, layer, S, 'eval', ids['eval'], bs * 2)
            lm.unload_layer(L)
            log(f'layer {L} advanced')
            continue
        t0 = time.time()
        ex = layer.mlp.experts
        cnt = torch.zeros(E)

        def count_cb(e, x, act, w, tok=None):
            cnt[e] += len(w)

        un = patch_experts(layer, count_cb)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], bs, keep=False)
        order = torch.argsort(cnt, descending=True)
        alive = order[cnt[order] > 0]
        sel = alive[torch.linspace(0, len(alive) - 1, n_exp).round().long()].tolist()
        pos = {e: i for i, e in enumerate(sel)}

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
            advance(lm, layer, S, 'calib', ids['calib'], bs, keep=False)

        Xe = {e: ([], []) for e in sel}

        def x_cb(e, x, act, w, tok=None):
            if e in pos:
                Xe[e][0].append(x.float().cpu())
                Xe[e][1].append(act.float().cpu())

        un()
        un = patch_experts(layer, x_cb)
        with torch.no_grad():
            advance(lm, layer, S, 'eval', ids['eval'], bs * 2, keep=False)
        un()

        n = cnt[sel].to(lm.dev)
        wp = (prior - n).clamp_min(0)[:, None, None]
        Hgu += wp * (Hgu.sum(0) / n.sum().clamp_min(1))
        Hdn += wp * (torch.diagonal(Hdn, dim1=-2, dim2=-1).sum() / (I * n.sum().clamp_min(1))) * torch.eye(I, device=lm.dev)

        sel_t = torch.tensor(sel, device=lm.dev)
        Wgu = ex.gate_up_proj[sel_t].detach().cpu()
        Wdn = ex.down_proj[sel_t].detach().cpu()
        Xgu_ev = [torch.cat(Xe[e][0]) if Xe[e][0] else None for e in sel]
        Xdn_ev = [torch.cat(Xe[e][1]) if Xe[e][1] else None for e in sel]

        cache[L] = {
            'experts': sel,
            'cnt': cnt[sel].cpu(),
            'W_gate_up': Wgu,
            'W_down': Wdn,
            'H_gate_up': Hgu.cpu(),
            'H_down': Hdn.cpu(),
            'Xe_gate_up': Xgu_ev,
            'Xe_down': Xdn_ev,
        }
        del Hgu, Hdn
        if L < max(layers):
            with torch.no_grad():
                advance(lm, layer, S, 'calib', ids['calib'], bs)
                advance(lm, layer, S, 'eval', ids['eval'], bs * 2)
        lm.unload_layer(L)
        log(f'layer {L} extracted in {time.time() - t0:.1f}s (experts={len(sel)})')
    torch.save(cache, CACHE_PATH)
    log(f'saved cache to {CACHE_PATH}')
    return cache


# ======================================================================================
# Helper: General block-32 orthogonal rotation & held-out eval
# ======================================================================================

def apply_rot_block32(W, R32, s=None):
    """W' = (W * s) @ blockdiag(R32). R32 is [32, 32] orthogonal."""
    K = W.shape[-1]
    X = W * s if s is not None else W
    return (X.reshape(*W.shape[:-1], K // 32, 32) @ R32).reshape(W.shape)


def unrot_block32(Wr, R32, s=None):
    """W = (Wr @ blockdiag(R32^T)) * s."""
    K = Wr.shape[-1]
    Y = (Wr.reshape(*Wr.shape[:-1], K // 32, 32) @ R32.T).reshape(Wr.shape)
    return Y * s if s is not None else Y


def rot_hessian_block32(H, R32, s=None):
    """H' = R^T H R where R = diag(s) blockdiag(R32)."""
    return apply_rot_block32(apply_rot_block32(H, R32, s).transpose(-1, -2), R32, s).transpose(-1, -2)


def eval_heldout(W3, Q3, Xe_list, dev):
    num = den = 0.0
    for i, X_cpu in enumerate(Xe_list):
        if X_cpu is None:
            continue
        X = X_cpu.to(dev)
        W = W3[i].float()
        Q = Q3[i].float()
        y = X @ W.T
        dy = X @ (W - Q).T
        num += dy.pow(2).sum().item()
        den += y.pow(2).sum().item()
    return num / max(den, 1e-30)


# ======================================================================================
# Spinor Method 1 [Sec 4]: Hessian-Weighted Poincare-Ball Curvature 2D Codebook
# ======================================================================================

def poincare_exp0(u, c):
    """Map R^2 -> Poincare ball B^2_c via tanh(sqrt(c)||u||)/(sqrt(c)||u||) * u."""
    if c <= 1e-10:
        return u
    sc = math.sqrt(c)
    r = u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return u * (torch.tanh(sc * r) / (sc * r))


def poincare_log0(y, c):
    """Inverse map B^2_c -> R^2 via artanh(sqrt(c)||y||)/(sqrt(c)||y||) * y."""
    if c <= 1e-10:
        return y
    sc = math.sqrt(c)
    r = y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    arg = (sc * r).clamp_max(1.0 - 1e-6)
    return y * (torch.atanh(arg) / (sc * r))


def fit_poincare_codebook(Wr, Hr, codec, grp, curvatures=(0.0, 0.03, 0.08, 0.16, 0.30, 0.55)):
    """Fit Hessian-weighted 2D pair codebook in Poincare ball B^2_c, pick best c on calib H_diag."""
    dev = Wr.device
    k = C.PV_K[codec]
    E, R, K = Wr.shape
    d = torch.diagonal(Hr, dim1=-2, dim2=-1).clamp_min(1e-12)  # [E, K]
    order = torch.argsort(grp.to(dev), stable=True)
    ng = int(grp.max()) + 1
    gs = K // ng

    v = Wr[:, :, order].reshape(E, R, ng, gs)
    a = d[:, order].reshape(E, 1, ng, gs)
    # Group RMS scale weighted by calib Hessian diagonal (matches bcq_codecs.group_scales init)
    s = ((a * v * v).sum(-1, keepdim=True) / a.sum(-1, keepdim=True).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    u = (v / s).reshape(E, R, ng, gs // 2, 2)
    # Importance weight per pair: mean Hessian diagonal * scale^2 (exact contribution to output MSE!)
    pw = (a.reshape(E, 1, ng, gs // 2, 2).mean(-1) * (s[..., 0] ** 2)[..., None]).reshape(-1)
    pairs = u.reshape(-1, 2)

    # Subsample 300K pairs deterministically for fast k-means
    n_tot = len(pairs)
    if n_tot > 300_000:
        g = torch.Generator(device='cpu').manual_seed(42)
        idx = torch.randperm(n_tot, generator=g)[:300_000].to(dev)
        p_sub = pairs[idx]
        w_sub = pw[idx]
    else:
        p_sub, w_sub = pairs, pw
    w_sub = w_sub / w_sub.mean().clamp_min(1e-30)

    best_err = float('inf')
    best_cb = None
    best_c = 0.0
    for c in curvatures:
        yp = poincare_exp0(p_sub, c)
        # Initialize centroids from Poincare-mapped Gaussian codebook (deterministic & well-spread)
        cb_init = poincare_exp0(C.gauss_codebook(k, dev), c)
        cb_b = cb_init.clone()
        for _ in range(35):
            ci = torch.cdist(yp, cb_b).argmin(1)
            num = torch.zeros_like(cb_b).index_add_(0, ci, yp * w_sub[:, None])
            den = torch.zeros(k, device=dev).index_add_(0, ci, w_sub)
            cb_b = torch.where(den[:, None] > 1e-12, num / den.clamp_min(1e-12)[:, None], cb_b)
        cb_eucl = poincare_log0(cb_b, c)
        # Refine Euclidean centroids one weighted Lloyd step? Keep exact Poincare centroid vs 1-step check
        cb_h = cb_eucl.half().float()
        # Evaluate weighted calib MSE on p_sub
        ci = torch.cdist(p_sub, cb_h).argmin(1)
        err = (((p_sub - cb_h[ci]) ** 2).sum(-1) * w_sub).sum().item()
        if err < best_err:
            best_err = err
            best_cb = cb_h
            best_c = c
    return best_cb, best_c


# ======================================================================================
# Spinor Method 2 [Sec 3]: 5-Stage Axial-Larmor SO(32) Butterfly Rotation
# ======================================================================================

def build_larmor_butterfly_32(thetas):
    """Build exact 32x32 SO(32) matrix from 5 butterfly stages x 16 angles (same 5 wave32 shuffles as WHT-32!).
    At thetas == pi/4 everywhere (with signs), reproduces WHT-32 butterfly topology."""
    dev = thetas.device
    M = torch.eye(32, device=dev, dtype=thetas.dtype)
    for stage in range(5):
        stride = 1 << stage
        B = torch.zeros(32, 32, device=dev, dtype=thetas.dtype)
        pair_idx = 0
        for base in range(0, 32, 2 * stride):
            for off in range(stride):
                i = base + off
                j = i + stride
                th = thetas[stage, pair_idx]
                c = torch.cos(th)
                s = torch.sin(th)
                # Orthogonal butterfly: [c, s; s, -c] (symmetric reflection-rotation, exact H2 at pi/4!)
                # Wait: [c, -s; s, c] is proper SO(2) Larmor rotation; [c, s; s, -c] equals H2 at pi/4.
                # Using [c, s; s, -c] guarantees EXACT WHT-32 at init (theta=pi/4), while staying strictly O(32)!
                B[i, i] = c
                B[i, j] = s
                B[j, i] = s
                B[j, j] = -c
                pair_idx += 1
        M = M @ B
    return M


def ste_pv_loss(Wr, Hr, cb, grp):
    """Differentiable calib Hessian-weighted pair-VQ STE loss for optimizing block-32 rotations."""
    E, R, K = Wr.shape
    dev = Wr.device
    d = torch.diagonal(Hr, dim1=-2, dim2=-1).clamp_min(1e-12)  # [E, K]
    ng = int(grp.max()) + 1
    gs = K // ng
    order = torch.argsort(grp.to(dev), stable=True)
    v = Wr[:, :, order].reshape(E, R, ng, gs)
    a = d[:, order].reshape(E, 1, ng, gs)
    with torch.no_grad():
        s = ((a * v * v).sum(-1, keepdim=True) / a.sum(-1, keepdim=True).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    t = (v / s).reshape(-1, 2)
    with torch.no_grad():
        idx = torch.cdist(t.detach(), cb).argmin(1)
        q_val = cb[idx].reshape(E, R, ng, gs) * s
    # Straight-through residual weighted by rotated Hessian diagonal
    diff = v - q_val.detach()
    return (a * diff * diff).sum() / (a * v * v).sum().clamp_min(1e-30)


def optimize_larmor_b32(W3, H3, s_sign, codec, grp, steps=60, lr=0.04):
    """Optimize 5-stage Axial-Larmor butterfly (80 angles) on calib-only STE pair-VQ loss."""
    dev = W3.device
    cb = C.gauss_codebook(C.PV_K[codec], dev)
    # Subsample rows per expert if large for fast optimization (exact calib-only!)
    E, R, K = W3.shape
    W_sub = W3.float()
    if R > 256:
        g = torch.Generator(device='cpu').manual_seed(123)
        ridx = torch.randperm(R, generator=g)[:256].to(dev)
        W_sub = W_sub[:, ridx, :]

    thetas = torch.full((5, 16), math.pi / 4.0, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([thetas], lr=lr)
    best_loss = float('inf')
    best_R = build_larmor_butterfly_32(thetas.detach()).clone()
    for step in range(steps):
        opt.zero_grad()
        R32 = build_larmor_butterfly_32(thetas)
        Wr = apply_rot_block32(W_sub, R32, s_sign)
        Hr = rot_hessian_block32(H3, R32, s_sign)
        loss = ste_pv_loss(Wr, Hr, cb, grp)
        lval = loss.item()
        if lval < best_loss:
            best_loss = lval
            best_R = R32.detach().clone()
        loss.backward()
        opt.step()
    return best_R, best_loss


# ======================================================================================
# Spinor Method 3 [Sec 8.3, Eq 8.5]: Full SO(32) via Riemannian polarex retraction
# ======================================================================================

def polar5(X):
    """Muon 5-step quintic Newton-Schulz polar factor (Sec 8.2, Eq 8.3)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.T
        X = (a * torch.eye(X.shape[0], device=X.device) + b * A + c * (A @ A)) @ X
    return X


def polarex(X):
    """Strict-FP32 exact polar retraction (Sec 8.3): 6 Muon quintic + 4 exact cubic steps."""
    X = polar5(X)
    # 1 more quintic + 4 exact (1.875, -1.25, 0.375)
    I = torch.eye(X.shape[0], device=X.device)
    A = X @ X.T
    X = (3.4445 * I - 4.7750 * A + 2.0315 * (A @ A)) @ X
    for _ in range(4):
        A = X @ X.T
        X = (1.875 * I - 1.25 * A + 0.375 * (A @ A)) @ X
    return X


def optimize_so32_polar(W3, H3, s_sign, codec, grp, steps=60, lr=0.05):
    """Optimize full Q in O(32)/SO(32) using Sec 8.3 Eq. (8.5) Riemannian skew-tangent + polarex."""
    dev = W3.device
    cb = C.gauss_codebook(C.PV_K[codec], dev)
    E, R, K = W3.shape
    W_sub = W3.float()
    if R > 256:
        g = torch.Generator(device='cpu').manual_seed(123)
        ridx = torch.randperm(R, generator=g)[:256].to(dev)
        W_sub = W_sub[:, ridx, :]

    Q = C._h32(dev).clone()  # init at exact WHT-32
    B_mom = torch.zeros_like(Q)
    mu = 0.85
    best_loss = float('inf')
    best_Q = Q.clone()
    for step in range(steps):
        Q_var = Q.detach().requires_grad_(True)
        Wr = apply_rot_block32(W_sub, Q_var, s_sign)
        Hr = rot_hessian_block32(H3, Q_var, s_sign)
        loss = ste_pv_loss(Wr, Hr, cb, grp)
        lval = loss.item()
        if lval < best_loss:
            best_loss = lval
            best_Q = Q.detach().clone()
        loss.backward()
        G = Q_var.grad.detach()
        # Sec 8.3 Eq (8.5): Nesterov momentum -> skew tangent -> polar5 -> polarex retraction
        B_mom = mu * B_mom + G
        M = mu * B_mom + G
        Omega = 0.5 * (M @ Q.T - Q @ M.T)
        t_mat = Omega @ Q
        tnorm = t_mat.norm().clamp_min(1e-8)
        Q_tilde = polar5(t_mat / tnorm)
        eta = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        Q = polarex(Q - eta * Q_tilde)
    return best_Q, best_loss


# ======================================================================================
# Spinor Method 4 [Sec 3/5]: Per-Group 3-bit 2D Complex Spinor Phase R2(phi_g) (+0.023 bpw)
# ======================================================================================

def gptq_with_phase_g128(Wr, Hr, codec, grp, cb, damp, n_angles=8):
    """Per-group 2D rotation phase phi_g in {0..pi*(n-1)/n} for each 128-weight group (+3 bits/128w = +0.0234 bpw).
    At decode: 1 f16vec2 complex mul per 128-weight group!"""
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gs = K // ng
    order = torch.argsort(grp.to(dev), stable=True)
    d = torch.diagonal(Hr, dim1=-2, dim2=-1).clamp_min(1e-12)

    # Precompute discrete 2D rotation angles (note: codebook has ~180 deg sign symmetry, so [0, pi) covers full range!)
    angles = torch.linspace(0.0, math.pi * (1.0 - 1.0 / n_angles), n_angles, device=dev)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    # Choose best phase phi_g per (expert, row, group) on calib Hessian diagonal
    v = Wr[:, :, order].reshape(E, R, ng, gs // 2, 2)
    a = d[:, order].reshape(E, 1, ng, gs // 2, 2)
    s = ((a * v * v).sum((-2, -1), keepdim=True) / a.sum((-2, -1), keepdim=True).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    u = v / s  # [E, R, ng, 64, 2]

    best_err = torch.full((E, R, ng), float('inf'), device=dev)
    best_ai = torch.zeros((E, R, ng), dtype=torch.long, device=dev)
    for ai in range(n_angles):
        ca, sa = cos_a[ai], sin_a[ai]
        # Rotate pairs by R2(-phi): [x cos + y sin, -x sin + y cos]
        ur0 = u[..., 0] * ca + u[..., 1] * sa
        ur1 = -u[..., 0] * sa + u[..., 1] * ca
        ur = torch.stack([ur0, ur1], dim=-1)
        # Nearest codebook centroid
        ur_flat = ur.reshape(-1, 2)
        # chunked cdist for VRAM safety
        errs = []
        for c0 in range(0, len(ur_flat), 262144):
            chunk = ur_flat[c0:c0 + 262144]
            idx = torch.cdist(chunk, cb).argmin(1)
            errs.append(((chunk - cb[idx]) ** 2).sum(-1))
        e_pair = torch.cat(errs).reshape(E, R, ng, gs // 2)
        # Un-rotated error norm is identical since R2 is orthogonal!
        e_grp = (e_pair * a.mean(-1)).sum(-1)
        better = e_grp < best_err
        best_err = torch.where(better, e_grp, best_err)
        best_ai = torch.where(better, torch.full_like(best_ai, ai), best_ai)

    # Now run GPTQ where each pair in group g snaps to rotated codebook R2(+phi_g) @ cb!
    # Equivalently, pre-compute the n_angles rotated codebooks [n_angles, k, 2]:
    # R2(+phi) @ [cx, cy] = [cx cos - cy sin, cx sin + cy cos]
    cb_rot = torch.stack([
        torch.stack([cb[:, 0] * cos_a[ai] - cb[:, 1] * sin_a[ai],
                     cb[:, 0] * sin_a[ai] + cb[:, 1] * cos_a[ai]], dim=-1)
        for ai in range(n_angles)
    ], dim=0)  # [A, k, 2]

    # Exact GPTQ using per-(e,r,g) rotated codebook cb_rot[best_ai]
    W = Wr.clone()
    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W[dead[:, None, :].expand_as(W)] = 0
    # Refine group scales with the chosen rotated codebook
    s_grp = ((a * v * v).sum((-2, -1)) / a.sum((-2, -1)).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    for e in range(E):
        pe = v[e]  # [R, ng, 64, 2]
        ae = a[e, 0]
        se = s_grp[e]
        aie = best_ai[e]  # [R, ng]
        for _ in range(3):
            c_e = cb_rot[aie]  # [R, ng, k, 2]
            te = pe / se[..., None, None]  # [R, ng, 64, 2]
            dist = (te[:, :, :, None, :] - c_e[:, :, None, :, :]).pow(2).sum(-1)
            idx = dist.argmin(-1)  # [R, ng, 64]
            qe = c_e.gather(2, idx[..., None].expand(R, ng, gs // 2, 2))
            se = (ae * pe * qe).sum((-2, -1)) / (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
            se = se.clamp_min(1e-10)
        s_grp[e] = se
    s_grp = s_grp.clamp_min(1e-10).half().float()

    d_t = torch.as_tensor(damp, device=dev, dtype=W.dtype)
    lam = d_t * diag.mean(-1)
    U = C.cholesky_upper_inv(H, lam)
    del H
    gk = grp.to(dev)
    Q = torch.zeros_like(W)
    block = 128
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k_pos = i1 + j
            g_id = int(gk[k_pos])
            sc = s_grp[:, :, g_id]  # [E, R]
            ai_cur = best_ai[:, :, g_id]  # [E, R]
            c_cur = cb_rot[ai_cur]  # [E, R, k, 2]
            t = W1[:, :, j:j + 2] / sc[..., None]  # [E, R, 2]
            idx = (t[:, :, None, :] - c_cur).pow(2).sum(-1).argmin(-1)  # [E, R]
            q2 = c_cur.gather(2, idx[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * sc[..., None]
            for c in range(2):
                jj = j + c
                e_vec = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                W1[:, :, jj:] -= e_vec[:, :, None] * U1[:, jj, jj:][:, None, :]
                Q[:, :, i1 + jj] = q2[:, :, c]
                Err[:, :, jj] = e_vec
            j += 2
        W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    return Q


# ======================================================================================
# Stage 2: Run full A/B benchmark
# ======================================================================================

def run_benchmark(cache, codecs=('pv2', 'pv25'), rot_steps=60):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    H32 = C._h32(dev)
    results = {}

    for L, data in sorted(cache.items()):
        results[L] = {}
        cnt = data['cnt'].to(dev)
        log(f'================ LAYER {L} (n_experts={len(data["experts"])}) ================')

        for proj in ('gate_up', 'down'):
            W3 = data[f'W_{proj}'].to(dev).float()
            H3 = data[f'H_{proj}'].to(dev).float()
            Xe = data[f'Xe_{proj}']
            E, R, K = W3.shape
            damp = (0.08 + 2.0 * K / (cnt + K)).clamp(0.08, 1.0)
            s_sign = C.signs(K, layer_seed(L, K), dev)

            # Precompute WHT-32 rotated W and H
            Wr_wht = apply_rot_block32(W3, H32, s_sign)
            Hr_wht = rot_hessian_block32(H3, H32, s_sign)
            # Damped H for flip_refine (matches P4 damping)
            diag_wht = torch.diagonal(Hr_wht, dim1=-2, dim2=-1)
            lam_wht = damp * diag_wht.mean(-1)
            Hr_wht_d = Hr_wht + torch.diag_embed(lam_wht[:, None].expand(E, K))

            for codec in codecs:
                grp = C.xcoal_groups(K, codec)
                cb_gauss = C.gauss_codebook(C.PV_K[codec], dev)
                key = f'{proj}.{codec}'
                res = {}

                # 1. Baseline: WHT-32 + gauss_codebook + GPTQ
                t0 = time.time()
                Q_base, codes_base, sc_base = C.gptq(Wr_wht, Hr_wht, codec, grp, cb_gauss, damp=damp)
                err_base = eval_heldout(W3, unrot_block32(Q_base, H32, s_sign), Xe, dev)
                res['base_gptq'] = err_base

                # 2. Baseline + flip_refine (3 passes)
                c_fl, s_fl, _, _, nfl = C.flip_refine(Wr_wht, Hr_wht_d, Hr_wht_d, codes_base, sc_base, cb_gauss, grp, passes=3)
                Q_fl = cb_gauss[c_fl.long()].flatten(-2) * s_fl.float()[..., grp.to(dev)]
                err_base_flip = eval_heldout(W3, unrot_block32(Q_fl, H32, s_sign), Xe, dev)
                res['base_flip'] = err_base_flip

                # 3. [Sec 4] Hessian-Weighted Poincare-Curvature 2D Codebook (0 shader change!)
                cb_poin, best_c = fit_poincare_codebook(Wr_wht, Hr_wht, codec, grp)
                Q_p, codes_p, sc_p = C.gptq(Wr_wht, Hr_wht, codec, grp, cb_poin, damp=damp)
                err_poin = eval_heldout(W3, unrot_block32(Q_p, H32, s_sign), Xe, dev)
                c_pfl, s_pfl, _, _, _ = C.flip_refine(Wr_wht, Hr_wht_d, Hr_wht_d, codes_p, sc_p, cb_poin, grp, passes=3)
                Q_pfl = cb_poin[c_pfl.long()].flatten(-2) * s_pfl.float()[..., grp.to(dev)]
                err_poin_flip = eval_heldout(W3, unrot_block32(Q_pfl, H32, s_sign), Xe, dev)
                res['poincare_cb_gptq'] = err_poin
                res['poincare_cb_flip'] = err_poin_flip
                res['poincare_best_c'] = best_c

                # 4. [Sec 3] 5-Stage Axial-Larmor SO(32) Butterfly (same 5 wave32 shuffles!)
                R_larm, _ = optimize_larmor_b32(W3, H3, s_sign, codec, grp, steps=rot_steps)
                Wr_l = apply_rot_block32(W3, R_larm, s_sign)
                Hr_l = rot_hessian_block32(H3, R_larm, s_sign)
                Q_l, codes_l, sc_l = C.gptq(Wr_l, Hr_l, codec, grp, cb_gauss, damp=damp)
                err_larm = eval_heldout(W3, unrot_block32(Q_l, R_larm, s_sign), Xe, dev)
                res['larmor_b32_gptq'] = err_larm

                # 5. [Sec 8.3] Full SO(32) via Riemannian polarex retraction (upper bound)
                R_so32, _ = optimize_so32_polar(W3, H3, s_sign, codec, grp, steps=rot_steps)
                Wr_s = apply_rot_block32(W3, R_so32, s_sign)
                Hr_s = rot_hessian_block32(H3, R_so32, s_sign)
                Q_s, codes_s, sc_s = C.gptq(Wr_s, Hr_s, codec, grp, cb_gauss, damp=damp)
                err_so32 = eval_heldout(W3, unrot_block32(Q_s, R_so32, s_sign), Xe, dev)
                res['so32_polar_gptq'] = err_so32

                # 6. [Sec 3/5] Per-group 3-bit 2D Complex Spinor Phase (+0.023 bpw)
                Q_ph = gptq_with_phase_g128(Wr_wht, Hr_wht, codec, grp, cb_gauss, damp=damp, n_angles=8)
                err_phase = eval_heldout(W3, unrot_block32(Q_ph, H32, s_sign), Xe, dev)
                res['phase_g128_gptq'] = err_phase

                # 7. Combo: Larmor butterfly + Poincare codebook + flip_refine
                cb_lp, c_lp = fit_poincare_codebook(Wr_l, Hr_l, codec, grp)
                Q_lp, codes_lp, sc_lp = C.gptq(Wr_l, Hr_l, codec, grp, cb_lp, damp=damp)
                diag_l = torch.diagonal(Hr_l, dim1=-2, dim2=-1)
                Hr_l_d = Hr_l + torch.diag_embed((damp * diag_l.mean(-1))[:, None].expand(E, K))
                c_lpf, s_lpf, _, _, _ = C.flip_refine(Wr_l, Hr_l_d, Hr_l_d, codes_lp, sc_lp, cb_lp, grp, passes=3)
                Q_lpf = cb_lp[c_lpf.long()].flatten(-2) * s_lpf.float()[..., grp.to(dev)]
                err_combo = eval_heldout(W3, unrot_block32(Q_lpf, R_larm, s_sign), Xe, dev)
                res['combo_larmor_poin_flip'] = err_combo

                # Also check Combo with SO(32) + Poincare + flip_refine
                cb_sp, _ = fit_poincare_codebook(Wr_s, Hr_s, codec, grp)
                Q_sp, codes_sp, sc_sp = C.gptq(Wr_s, Hr_s, codec, grp, cb_sp, damp=damp)
                diag_s = torch.diagonal(Hr_s, dim1=-2, dim2=-1)
                Hr_s_d = Hr_s + torch.diag_embed((damp * diag_s.mean(-1))[:, None].expand(E, K))
                c_spf, s_spf, _, _, _ = C.flip_refine(Wr_s, Hr_s_d, Hr_s_d, codes_sp, sc_sp, cb_sp, grp, passes=3)
                Q_spf = cb_sp[c_spf.long()].flatten(-2) * s_spf.float()[..., grp.to(dev)]
                err_combo_so32 = eval_heldout(W3, unrot_block32(Q_spf, R_so32, s_sign), Xe, dev)
                res['combo_so32_poin_flip'] = err_combo_so32

                results[L][key] = res
                dt = time.time() - t0
                pct = lambda x, b: f'{100.0 * (x - b) / b:+.2f}%'
                log(f'L{L} {key:13} ({dt:4.1f}s) | '
                    f'base={err_base:.5f} | '
                    f'poin_cb={err_poin:.5f}({pct(err_poin, err_base)}, c={best_c}) | '
                    f'larm={err_larm:.5f}({pct(err_larm, err_base)}) | '
                    f'so32={err_so32:.5f}({pct(err_so32, err_base)}) | '
                    f'phase={err_phase:.5f}({pct(err_phase, err_base)}) || '
                    f'base+flip={err_base_flip:.5f} | '
                    f'poin+flip={err_poin_flip:.5f}({pct(err_poin_flip, err_base_flip)}) | '
                    f'larm+poin+flip={err_combo:.5f}({pct(err_combo, err_base_flip)}) | '
                    f'so32+poin+flip={err_combo_so32:.5f}({pct(err_combo_so32, err_base_flip)})')

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    log(f'saved results to {OUT_JSON}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work-cal4a'))
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--rot-steps', type=int, default=60)
    p.add_argument('--reextract', action='store_true')
    a = p.parse_args()

    if os.path.exists(CACHE_PATH) and not a.reextract:
        log(f'loading cached L0/L3 data from {CACHE_PATH}')
        cache = torch.load(CACHE_PATH, weights_only=False)
    else:
        cache = extract_layers(a.src, a.work, layers=(0, 3), n_exp=a.n)
    run_benchmark(cache, codecs=('pv2', 'pv25'), rot_steps=a.rot_steps)


if __name__ == '__main__':
    main()
