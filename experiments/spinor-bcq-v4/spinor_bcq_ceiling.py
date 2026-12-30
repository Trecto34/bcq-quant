#!/usr/bin/env python3
"""Push zero-extra-byte Spinor-BCQ (exact same 1 u8 scale byte per 128 weights!) to its mathematical ceiling.

All candidates decode with the EXACT SAME BC-250 / CUDA 2-accumulator inner loop:
    a = sum_p v_p * x_p          (existing fma)
    b = sum_p v_p * x_p.yx       (1 extra packed fma per pair)
    out = s_g * (M00*a.x + M11*a.y + M01*b.y + M10*b.x)   (once per 128 weights!)

Where M_g is ANY 2x2 matrix from a tiny 8- or 16-entry constant table in registers!

Tests on cached Layer 0 & Layer 3 Qwen4-35B-A3B (16 experts hot..cold, strictly held-out eval):
  0. prod_8s0p        : Exact production BCQ (8-bit linear scale, no phase, gauss_codebook)
  1. 5s_lin_3p_SO2    : 5-bit linear scale + 3-bit SO(2) (8 angles) [prev winner]
  2. 5s_pow_3p_SO2    : 5-bit power-spaced scale + 3-bit SO(2) (8 angles)
  3. 4s_pow_4p_SO2    : 4-bit power-spaced scale + 4-bit SO(2) (16 angles)
  4. 4s_pow_4p_O2     : 4-bit power-spaced scale + O(2) (8 angles x 2 reflections = 16)
  5. 4s_pow_4p_SL2    : 4-bit power-spaced scale + SL(2,R) (4 angles x 4 squeeze/boosts, or 8x2)
  6. 5s_pow_3p_SL2    : 5-bit power-spaced scale + 8-entry SL(2,R) (4 angles x 2 squeezes)
  7. 3s_pow_5p_GL2    : 3-bit power-spaced scale + 32-entry GL(2) (8 angles x 2 refl x 2 squeeze)
  8. orbit_cb_*       : Model-agnostic Orbit-K-Means Spinor 2D codebook (trained on synthetic N(0,1)
                        groups of 64 pairs ONLY - zero data leakage!) paired with best 0-byte u8 splits!
"""
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, '/home/trecto/bcq-quant/code')
sys.path.insert(0, '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch')
import bcq_codecs as C  # noqa: E402
import spinor_bcq_ab as S  # noqa: E402

OUT_JSON = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/spinor_bcq_ceiling_results.json'


# ======================================================================================
# Scale quantizers (all store 1 fp16 super-scale s_row per row + b-bit index per group)
# ======================================================================================

def quant_scales_linear(s, nbits):
    maxq = float((1 << nbits) - 1)
    s = s.float()
    smax = s.amax(-1, keepdim=True)
    srow = (smax / maxq).half()
    den = torch.where(srow > 0, srow, torch.ones_like(srow)).float()
    q = torch.clamp(torch.round(s / den), 1.0, maxq)
    return q * srow.float()


def quant_scales_power(s, nbits, gamma=1.5, rmin=0.08):
    """Non-linear (power-spaced) scale grid in [rmin, 1.0] * s_row, using 2^nbits - 1 nonzero levels
    (level 0 reserved for dead/zero groups). Better relative precision for small scales at 3-5 bits!"""
    nlev = (1 << nbits) - 1
    s = s.float()
    smax = s.amax(-1, keepdim=True).half()  # store row max directly as f16 super-scale!
    den = torch.where(smax > 0, smax, torch.ones_like(smax)).float()
    t = (s / den).clamp(0.0, 1.0)
    # Grid levels: rmin + (1 - rmin) * (u ** gamma) for u in linspace(0, 1, nlev)
    u = torch.linspace(0.0, 1.0, nlev, device=s.device)
    grid = (rmin + (1.0 - rmin) * (u ** gamma)).half().float()  # exact f16 LUT in shader!
    # Nearest grid level
    mid = 0.5 * (grid[1:] + grid[:-1])
    idx = torch.bucketize(t.contiguous(), mid)
    return grid[idx] * smax.float()


# ======================================================================================
# 2x2 Matrix families M in GL(2, R) (all det ~ +-1, same 4-scalar group-end decode!)
# ======================================================================================

def make_so2(n_angles, dev):
    angles = torch.linspace(0.0, math.pi * (1.0 - 1.0 / n_angles), n_angles, device=dev)
    c, s = torch.cos(angles), torch.sin(angles)
    # M = [[c, -s], [s, c]]
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def make_o2(n_angles, dev):
    # n_angles rotations + n_angles improper rotations (reflections) = 2*n_angles
    R = make_so2(n_angles, dev)
    F = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=dev)
    return torch.cat([R, R @ F], dim=0)


def make_sl2_squeeze(n_angles, alphas, dev):
    """SL(2, R) hyperbolic squeeze/boost + rotation: M = R2(phi) @ diag(alpha, 1/alpha).
    Wait: for alpha=1.0 it's pure SO(2); for alpha != 1 it stretches axis 0 and compresses axis 1!"""
    R = make_so2(n_angles, dev)
    mats = []
    for a in alphas:
        D = torch.tensor([[a, 0.0], [0.0, 1.0 / a]], device=dev)
        mats.append(R @ D)
    return torch.cat(mats, dim=0)


def make_gl2_o2_squeeze(n_angles, alphas, dev):
    """O(2) x squeeze: rotations + reflections x hyperbolic squeezes."""
    R = make_o2(n_angles, dev)
    mats = []
    for a in alphas:
        D = torch.tensor([[a, 0.0], [0.0, 1.0 / a]], device=dev)
        mats.append(R @ D)
    return torch.cat(mats, dim=0)


# ======================================================================================
# Orbit-K-Means: Model-Agnostic Spinor 2D Codebook trained ONLY on synthetic N(0,1)
# ======================================================================================

_ORBIT_CACHE = {}


def orbit_gauss_codebook(k, M_table, dev, name='', n_groups=16000, group_pairs=64, iters=25, seed=1234):
    """Train an optimal 2D codebook under the group action M_table [A, 2, 2] on synthetic N(0,1)
    groups of 64 pairs (exact WHT-32 128-weight group model, ZERO real-model data leakage!).

    Each group G of 64 pairs picks its best M_a in M_table, aligns its pairs via M_a^{-1} (exact LS
    centroid update solves sum_g M_{a_g}^T M_{a_g} c_j = sum_g M_{a_g}^T x_p), breaking rotational
    symmetry deliberately when it lowers MSE!
    """
    key = (k, name)
    if key in _ORBIT_CACHE:
        return _ORBIT_CACHE[key].to(dev)

    g = torch.Generator(device='cpu').manual_seed(seed)
    X = torch.randn(n_groups, group_pairs, 2, generator=g).to(dev)  # [Ng, 64, 2]
    # Normalize each group's RMS to 1.0 (matches BCQ group scale normalization!)
    rms = X.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
    X = X / rms

    A = M_table.shape[0]
    M_f = M_table.float().to(dev)  # [A, 2, 2]
    MtM = M_f.transpose(-1, -2) @ M_f  # [A, 2, 2]

    # Start from standard gauss_codebook + tiny symmetry-breaking nudge so orbit-k-means can specialize!
    cb = C.gauss_codebook(k, dev).clone()
    # Add small structured anisotropy seed (5% elongation along x) so orbit-kmeans doesn't sit on an unstable saddle
    cb[:, 0] *= 1.05
    cb[:, 1] *= 0.95

    for it in range(iters):
        # Precompute transformed codebooks: cb_a[a, j] = M_a @ cb[j] -> [A, k, 2]
        cb_a = torch.einsum('aij,kj->aki', M_f, cb)  # [A, k, 2]

        # Assign best transform a_g per group (in chunks for memory)
        best_a = torch.empty(n_groups, dtype=torch.long, device=dev)
        best_idx = torch.empty(n_groups, group_pairs, dtype=torch.long, device=dev)
        for g0 in range(0, n_groups, 2048):
            xg = X[g0:g0 + 2048]  # [B, 64, 2]
            B = xg.shape[0]
            best_e = torch.full((B,), float('inf'), device=dev)
            ba = torch.zeros(B, dtype=torch.long, device=dev)
            bi = torch.zeros(B, group_pairs, dtype=torch.long, device=dev)
            for a in range(A):
                # dist: [B, 64, k]
                ca = cb_a[a]  # [k, 2]
                d = torch.cdist(xg.reshape(-1, 2), ca)  # [B*64, k]
                dmin, imin = d.min(dim=1)
                eg = (dmin * dmin).reshape(B, group_pairs).sum(dim=1)
                better = eg < best_e
                best_e = torch.where(better, eg, best_e)
                ba = torch.where(better, torch.full_like(ba, a), ba)
                bi = torch.where(better[:, None], imin.reshape(B, group_pairs), bi)
            best_a[g0:g0 + 2048] = ba
            best_idx[g0:g0 + 2048] = bi

        # Exact least-squares update for each centroid j in 0..k-1:
        # min_c sum_{p: idx=j} ||M_{a_p} c - x_p||^2  =>  (sum M^T M) c_j = sum M^T x_p
        # Vectorized over all pairs!
        a_flat = best_a[:, None].expand(n_groups, group_pairs).reshape(-1)  # [N]
        idx_flat = best_idx.reshape(-1)  # [N]
        x_flat = X.reshape(-1, 2)  # [N, 2]

        # M^T x for each pair: [N, 2]
        Mtx = torch.einsum('nij,nj->ni', M_f[a_flat].transpose(-1, -2), x_flat)
        rhs = torch.zeros(k, 2, device=dev).index_add_(0, idx_flat, Mtx)
        lhs = torch.zeros(k, 2, 2, device=dev).index_add_(0, idx_flat, MtM[a_flat])
        # Regularize empty clusters
        cnt = torch.zeros(k, device=dev).index_add_(0, idx_flat, torch.ones_like(idx_flat, dtype=torch.float32))
        lhs_reg = lhs + 1e-6 * torch.eye(2, device=dev)[None]
        cb_new = torch.linalg.solve(lhs_reg, rhs[..., None])[..., 0]
        cb = torch.where(cnt[:, None] > 1.0, cb_new, cb)

    cb = cb.half().float()
    _ORBIT_CACHE[key] = cb.cpu()
    return cb


# ======================================================================================
# Unified General M-Table GPTQ + Flip-Refine (supports ANY 2x2 M_table + scale grid!)
# ======================================================================================

def gptq_m_and_flip(Wr, Hr, Hr_d, codec, grp, cb, damp, M_table, scale_fn,
                    flip_passes=3, refine_m_in_flip=False):
    """Exact GPTQ + Hessian-space flip_refine for arbitrary 2x2 transform table M_table [A, 2, 2]."""
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gs = K // ng
    order = torch.argsort(grp.to(dev), stable=True)
    d = torch.diagonal(Hr, dim1=-2, dim2=-1).clamp_min(1e-12)

    A = M_table.shape[0]
    M_f = M_table.float().to(dev)
    cb_rot = torch.einsum('aij,kj->aki', M_f, cb)  # [A, k, 2]

    v = Wr[:, :, order].reshape(E, R, ng, gs // 2, 2)
    a = d[:, order].reshape(E, 1, ng, gs // 2, 2)
    s = ((a * v * v).sum((-2, -1), keepdim=True) / a.sum((-2, -1), keepdim=True).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    u = v / s  # [E, R, ng, 64, 2]

    # Pick best transform M_a per (E, R, ng) on calib Hessian diagonal (including exact per-a optimal scale!)
    best_err = torch.full((E, R, ng), float('inf'), device=dev)
    best_ai = torch.zeros((E, R, ng), dtype=torch.long, device=dev)
    u_flat = u.reshape(-1, 2)
    a_pair = a.mean(-1)  # [E, 1, ng, 64]
    for ai in range(A):
        ca = cb_rot[ai]  # [k, 2]
        # Nearest centroid in transformed codebook ca (handles non-orthogonal SL(2) accurately!)
        errs = []
        for c0 in range(0, len(u_flat), 262144):
            ch = u_flat[c0:c0 + 262144]
            idx = torch.cdist(ch, ca).argmin(1)
            errs.append(((ch - ca[idx]) ** 2).sum(-1))
        e_grp = (torch.cat(errs).reshape(E, R, ng, gs // 2) * a_pair).sum(-1)
        better = e_grp < best_err
        best_err = torch.where(better, e_grp, best_err)
        best_ai = torch.where(better, torch.full_like(best_ai, ai), best_ai)

    # 3-iter weighted LS scale refine with chosen M_a, then quantize scale with scale_fn
    s_grp = s[..., 0, 0].clone()
    for e in range(E):
        pe, ae, se, aie = v[e], a[e, 0], s_grp[e], best_ai[e]
        c_e = cb_rot[aie]  # [R, ng, k, 2]
        for _ in range(3):
            te = pe / se[..., None, None]
            idx = (te[:, :, :, None, :] - c_e[:, :, None, :, :]).pow(2).sum(-1).argmin(-1)
            qe = c_e.gather(2, idx[..., None].expand(R, ng, gs // 2, 2))
            se = (ae * pe * qe).sum((-2, -1)) / (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
            se = se.clamp_min(1e-10)
        s_grp[e] = se
    s_grp = scale_fn(s_grp.clamp_min(1e-10))

    # Exact GPTQ
    W = Wr.clone()
    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W[dead[:, None, :].expand_as(W)] = 0
    lam = damp * diag.mean(-1)
    U = C.cholesky_upper_inv(H, lam)
    del H
    gk = grp.to(dev)
    codes = torch.zeros(E, R, K // 2, dtype=torch.long, device=dev)
    for i1 in range(0, K, 128):
        i2 = min(i1 + 128, K)
        W1 = W[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k_pos = i1 + j
            g_id = int(gk[k_pos])
            sc = s_grp[:, :, g_id]
            c_cur = cb_rot[best_ai[:, :, g_id]]
            t = W1[:, :, j:j + 2] / sc[..., None]
            idx = (t[:, :, None, :] - c_cur).pow(2).sum(-1).argmin(-1)
            codes[:, :, k_pos // 2] = idx
            q2 = c_cur.gather(2, idx[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * sc[..., None]
            for c in range(2):
                jj = j + c
                e_vec = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                W1[:, :, jj:] -= e_vec[:, :, None] * U1[:, jj, jj:][:, None, :]
                Err[:, :, jj] = e_vec
            j += 2
        W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]

    g_pair = gk[0::2]
    def deq_all(cds, sv, aiv):
        return (cb_rot[aiv[:, :, g_pair], cds] * sv[:, :, g_pair, None]).flatten(-2)

    if flip_passes <= 0:
        return deq_all(codes, s_grp, best_ai)

    # Exact flip_refine in Hessian space
    d_cb = torch.cdist(cb, cb)
    d_cb.fill_diagonal_(float('inf'))
    nbr = d_cb.topk(min(4, len(cb) - 1), largest=False).indices
    gl = gk.tolist()
    T = Wr @ Hr_d
    idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]

    for p_it in range(flip_passes):
        Rm = deq_all(codes, s_grp, best_ai) @ Hr_d - T
        for j in range(K // 2):
            c0 = 2 * j
            g_id = gl[c0]
            cur = codes[:, :, j]
            cand = nbr[cur]
            ai_g = best_ai[:, :, g_id]
            c_cand = cb_rot[ai_g[:, :, None], cand]
            c_cur_v = cb_rot[ai_g, cur][:, :, None, :]
            dl = (c_cand - c_cur_v) * s_grp[:, :, g_id, None, None]
            Hb = Hr_d[:, c0:c0 + 2, c0:c0 + 2]
            dE = 2 * (dl * Rm[:, :, None, c0:c0 + 2]).sum(-1) + torch.einsum('erci,eij,ercj->erc', dl, Hb, dl)
            best, bi = dE.min(-1)
            acc = best < 0
            if acc.any():
                step = dl.gather(2, bi[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * acc[..., None]
                Rm += step @ Hr_d[:, c0:c0 + 2, :]
                codes[:, :, j] = torch.where(acc, cand.gather(2, bi[..., None])[..., 0], cur)

        # Optional: re-check all A transforms per group under exact full Hessian energy (fixing greedy pre-GPTQ choice!)
        if refine_m_in_flip and A > 1 and p_it == 0:
            # Compute current full energy per row, then try switching each group g to another ai & re-snapping its codes
            # Fast version: re-select ai on the GPTQ-updated residual target (exact target in H_diag)
            Wh_cur = deq_all(codes, s_grp, best_ai)
            Rm_g = Wh_cur @ Hr_d - T
            for g in range(ng):
                ig = idx_g[g]  # [128]
                pair_idx = ig[0::2] // 2  # [64]
                Hg_sub = Hr_d[:, ig][:, :, ig]  # [E, 128, 128]
                # Current contribution of group g
                wg_old = Wh_cur[:, :, ig]  # [E, R, 128]
                # Target for group g keeping other groups fixed: solve Hg_sub @ wg_opt = Hg_sub @ wg_old - Rm_g[:, :, ig]
                # Diagonal approximation of step: wg_target = wg_old - Rm_g[:, :, ig] / diag(Hg_sub)
                hd = torch.diagonal(Hg_sub, dim1=-2, dim2=-1).clamp_min(1e-12)  # [E, 128]
                wt = (wg_old - Rm_g[:, :, ig] / hd[:, None, :]).reshape(E, R, gs // 2, 2)
                sc_g = s_grp[:, :, g]  # [E, R]
                # Exact quadratic energy change for trying each transform ai in 0..A-1
                best_dE = torch.zeros(E, R, device=dev)
                best_ai_g = best_ai[:, :, g].clone()
                best_cds_g = codes[:, :, pair_idx].clone()
                best_wg_new = wg_old
                for ai in range(A):
                    ca = cb_rot[ai]  # [k, 2]
                    t_try = (wt / sc_g[:, :, None, None]).reshape(-1, 2)
                    c_try = torch.cdist(t_try, ca).argmin(1).reshape(E, R, gs // 2)
                    wg_new = (ca[c_try] * sc_g[:, :, None, None]).reshape(E, R, gs)
                    dw = wg_new - wg_old
                    dE_g = 2 * (dw * Rm_g[:, :, ig]).sum(-1) + ((dw @ Hg_sub) * dw).sum(-1)
                    better = dE_g < best_dE
                    if better.any():
                        best_dE = torch.where(better, dE_g, best_dE)
                        best_ai_g = torch.where(better, torch.full_like(best_ai_g, ai), best_ai_g)
                        best_cds_g = torch.where(better[:, :, None], c_try, best_cds_g)
                        best_wg_new = torch.where(better[:, :, None], wg_new, best_wg_new)
                if (best_dE < 0).any():
                    dw_acc = best_wg_new - wg_old
                    Rm_g = Rm_g + dw_acc @ Hr_d[:, ig, :]
                    Wh_cur[:, :, ig] = best_wg_new
                    best_ai[:, :, g] = best_ai_g
                    codes[:, :, pair_idx] = best_cds_g

        # Refit scales in exact scale_fn grid
        Q_un = cb_rot[best_ai[:, :, g_pair], codes].flatten(-2)
        A_m = Q_un.new_zeros(E, R, ng, ng)
        c_v = Q_un.new_zeros(E, R, ng)
        for g, ig in enumerate(idx_g):
            Pm = Q_un[..., ig] @ Hr_d[:, ig, :]
            for g2, ig2 in enumerate(idx_g):
                A_m[..., g, g2] = (Pm[..., ig2] * Q_un[..., ig2]).sum(-1)
            c_v[..., g] = (Q_un[..., ig] * T[..., ig]).sum(-1)
        A_m = 0.5 * (A_m + A_m.transpose(-1, -2))
        s_new = scale_fn(torch.linalg.solve_ex(A_m, c_v[..., None])[0][..., 0].clamp_min(1e-10))
        en = lambda sv: (sv[..., None, :] @ A_m @ sv[..., :, None])[..., 0, 0] - 2 * (sv * c_v).sum(-1)
        ok = torch.isfinite(s_new).all(-1) & (s_new > 1e-10).all(-1) & (en(s_new) < en(s_grp))
        s_grp = torch.where(ok[..., None], s_new, s_grp)

    return deq_all(codes, s_grp, best_ai)


def main():
    dev = 'cuda'
    cache = torch.load(S.CACHE_PATH, weights_only=False)
    H32 = C._h32(dev)

    # First check empirical scale ratios s_g / s_row on L0/L3 to verify rmin for power grid
    ratios = []
    for L in (0, 3):
        for proj in ('gate_up', 'down'):
            W3 = cache[L][f'W_{proj}'].to(dev).float()
            s_sign = C.signs(W3.shape[-1], S.layer_seed(L, W3.shape[-1]), dev)
            Wr = S.apply_rot_block32(W3, H32, s_sign)
            g = C.xcoal_groups(W3.shape[-1], 'pv2').to(dev)
            order = torch.argsort(g, stable=True)
            v = Wr[:, :, order].reshape(Wr.shape[0], Wr.shape[1], -1, 128)
            rms = v.pow(2).mean(-1).sqrt()
            r = (rms / rms.amax(-1, keepdim=True).clamp_min(1e-12)).flatten()
            ratios.append(r.cpu())
    r_all = torch.cat(ratios)
    qs = torch.quantile(r_all, torch.tensor([0.001, 0.01, 0.05, 0.1, 0.5, 0.9]))
    print('Empirical s_g/s_row quantiles [0.1%, 1%, 5%, 10%, 50%, 90%]:', [round(x, 3) for x in qs.tolist()])

    # Build 2x2 transform families (all strictly 0 extra bytes inside u8!)
    M_id = make_so2(1, dev)
    M_so2_8 = make_so2(8, dev)
    M_so2_16 = make_so2(16, dev)
    M_o2_16 = make_o2(8, dev)                          # 8 angles x 2 refl = 16
    M_sl2_16 = make_sl2_squeeze(8, [1.0, 1.18], dev)   # 8 angles x {iso, 1.18 squeeze} = 16
    M_sl2_16b = make_sl2_squeeze(4, [0.82, 0.94, 1.06, 1.22], dev)  # 4 angles x 4 squeezes = 16
    M_gl2_32 = make_gl2_o2_squeeze(8, [1.0, 1.18], dev)  # 8 angles x 2 refl x 2 squeeze = 32 (3s+5p)

    # Pre-train Orbit-K-Means Spinor 2D codebooks (100% synthetic N(0,1), zero real data!)
    t_orb = time.time()
    orbit_cbs = {}
    for codec in ('pv2', 'pv25', 'pv3'):
        k = C.PV_K[codec]
        orbit_cbs[(codec, 'so2_8')] = orbit_gauss_codebook(k, M_so2_8, dev, name='so2_8')
        orbit_cbs[(codec, 'so2_16')] = orbit_gauss_codebook(k, M_so2_16, dev, name='so2_16')
        orbit_cbs[(codec, 'o2_16')] = orbit_gauss_codebook(k, M_o2_16, dev, name='o2_16')
        orbit_cbs[(codec, 'sl2_16')] = orbit_gauss_codebook(k, M_sl2_16, dev, name='sl2_16')
    print(f'Trained synthetic Orbit-K-Means Spinor codebooks in {time.time() - t_orb:.1f}s')

    # Check anisotropy of learned orbit codebooks
    for codec in ('pv2', 'pv25', 'pv3'):
        cb = orbit_cbs[(codec, 'o2_16')]
        sx, sy = cb[:, 0].std().item(), cb[:, 1].std().item()
        print(f'  orbit_cb({codec}, o2_16): std_x={sx:.3f}, std_y={sy:.3f}, ratio={sx/sy:.3f}')

    # Define all 0-extra-byte u8 variants
    sc8_lin = lambda s: quant_scales_linear(s, 8)
    sc5_lin = lambda s: quant_scales_linear(s, 5)
    sc5_pow = lambda s: quant_scales_power(s, 5, gamma=1.4, rmin=0.15)
    sc4_pow = lambda s: quant_scales_power(s, 4, gamma=1.4, rmin=0.18)
    sc3_pow = lambda s: quant_scales_power(s, 3, gamma=1.3, rmin=0.22)

    configs = [
        ('prod_8s0p',       M_id,      sc8_lin, 'gauss',  False),
        ('5s_lin_SO2_8',    M_so2_8,   sc5_lin, 'gauss',  False),
        ('5s_pow_SO2_8',    M_so2_8,   sc5_pow, 'gauss',  False),
        ('4s_pow_SO2_16',   M_so2_16,  sc4_pow, 'gauss',  False),
        ('4s_pow_O2_16',    M_o2_16,   sc4_pow, 'gauss',  False),
        ('4s_pow_SL2_16',   M_sl2_16,  sc4_pow, 'gauss',  False),
        ('4s_pow_SL2_4x4',  M_sl2_16b, sc4_pow, 'gauss',  False),
        ('3s_pow_GL2_32',   M_gl2_32,  sc3_pow, 'gauss',  False),
        ('5s_pow_SO2_orb',  M_so2_8,   sc5_pow, 'so2_8',  False),
        ('4s_pow_O2_orb',   M_o2_16,   sc4_pow, 'o2_16',  False),
        ('4s_pow_SL2_orb',  M_sl2_16,  sc4_pow, 'sl2_16', False),
        ('4s_pow_SL2_orb+H',M_sl2_16,  sc4_pow, 'sl2_16', True),
        ('5s_pow_SO2_orb+H',M_so2_8,   sc5_pow, 'so2_8',  True),
    ]

    all_res = {}
    for L in (0, 3):
        all_res[L] = {}
        data = cache[L]
        cnt = data['cnt'].to(dev)
        for proj in ('gate_up', 'down'):
            W3 = data[f'W_{proj}'].to(dev).float()
            H3 = data[f'H_{proj}'].to(dev).float()
            Xe = data[f'Xe_{proj}']
            E, R, K = W3.shape
            damp = (0.08 + 2.0 * K / (cnt + K)).clamp(0.08, 1.0)
            s_sign = C.signs(K, S.layer_seed(L, K), dev)
            Wr = S.apply_rot_block32(W3, H32, s_sign)
            Hr = S.rot_hessian_block32(H3, H32, s_sign)
            diag = torch.diagonal(Hr, dim1=-2, dim2=-1)
            Hr_d = Hr + torch.diag_embed((damp * diag.mean(-1))[:, None].expand(E, K))

            for codec in ('pv2', 'pv25', 'pv3'):
                grp = C.xcoal_groups(K, codec)
                cb_g = C.gauss_codebook(C.PV_K[codec], dev)
                row = {}
                t0 = time.time()
                for name, M_t, s_fn, cb_kind, ref_m in configs:
                    cb = cb_g if cb_kind == 'gauss' else orbit_cbs[(codec, cb_kind)]
                    Qf = gptq_m_and_flip(Wr, Hr, Hr_d, codec, grp, cb, damp, M_t, s_fn,
                                         flip_passes=3, refine_m_in_flip=ref_m)
                    err = S.eval_heldout(W3, S.unrot_block32(Qf, H32, s_sign), Xe, dev)
                    row[name] = err
                all_res[L][f'{proj}.{codec}'] = row
                base = row['prod_8s0p']
                # Print compact summary sorted by error
                best_name = min(row, key=row.get)
                dt = time.time() - t0
                print(f'L{L} {proj:7} {codec:4} ({dt:4.1f}s) | base={base:.5f} | '
                      + ' | '.join(f'{n}:{100*(row[n]-base)/base:+.2f}%' for n in
                                   ('5s_lin_SO2_8', '4s_pow_SO2_16', '4s_pow_O2_16', '4s_pow_SL2_16',
                                    '3s_pow_GL2_32', '5s_pow_SO2_orb', '4s_pow_O2_orb', '4s_pow_SL2_orb', '4s_pow_SL2_orb+H'))
                      + f'  --> BEST: {best_name} ({row[best_name]:.5f}, {100*(row[best_name]-base)/base:+.2f}%)')

    with open(OUT_JSON, 'w') as f:
        json.dump(all_res, f, indent=2)
    print(f'Saved full results to {OUT_JSON}')


if __name__ == '__main__':
    main()
