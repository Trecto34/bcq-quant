#!/usr/bin/env python3
"""Testing 5 pure-math 0-extra-byte levers on cached Qwen4-35B-A3B Layer 0 & Layer 3 (held-out eval):

Lever 1 [0 shader change] : Exact 2x2 Mahalanobis Block-GPTQ (fixes Euclidean q_pair + stale c=1 bug!)
Lever 2 [0 shader change] : Pair-level act-order GPTQ (eliminate high-H pairs first, un-permute to XCOAL!)
Lever 3 [0 shader change] : Full-codebook flip_refine (all-k, not nn=4) + full-Hessian M_a refinement (+H)
Lever 4 [same u8 byte]    : Tight empirical-quantile scale grid ([0.62, 1.0] + tail) -> 4s/3s/2s splits!
Lever 5 [same 2-acc loop] : Joint EM-learned GL(2, R) 16/32/64-matrix Spinor dictionary + Orbit-K-Means CB
                            (trained purely on synthetic N(0,1) 64-pair groups - ZERO real-model leakage!)
"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, '/home/trecto/bcq-quant/code')
sys.path.insert(0, '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch')
import bcq_codecs as C  # noqa: E402
import spinor_bcq_ab as S  # noqa: E402
import spinor_bcq_ceiling as SC  # noqa: E402

OUT_JSON = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch/spinor_bcq_math_breakthrough.json'


# ======================================================================================
# Lever 4: Tight empirical-quantile scale grids matched to WHT-32 [0.64, 1.0] support!
# ======================================================================================

def make_tight_scale_fn(nbits):
    """Build exact f16 LUT scale quantizer in [0, 1] * s_row tailored to WHT-32 empirical support
    (99.9% in [0.64, 1.0], 99% in [0.74, 1.0], median 0.91). Reserves 0.0 for dead groups + 1-2 low tail levels."""
    if nbits == 8:
        return lambda s: SC.quant_scales_linear(s, 8)
    if nbits == 4:
        # 16 levels: 0.0 (dead), 0.30, 0.55, then 13 ultra-fine levels across [0.64, 1.00] (step 0.03 = +-1.5%!)
        vals = [0.0, 0.30, 0.55] + torch.linspace(0.64, 1.00, 13).tolist()
    elif nbits == 3:
        # 8 levels: 0.0 (dead), 0.48, then 6 levels across [0.66, 1.00] (step 0.068 = +-3.4%!)
        vals = [0.0, 0.48, 0.66, 0.73, 0.80, 0.87, 0.935, 1.00]
    elif nbits == 2:
        # 4 levels: 0.68, 0.81, 0.91, 1.00 (no dead-zero slot? Wait: if s_row==0, smax=0 handles dead rows!)
        vals = [0.68, 0.81, 0.91, 1.00]
    else:
        raise ValueError(nbits)

    def fn(s):
        s = s.float()
        smax = s.amax(-1, keepdim=True).half()
        den = torch.where(smax > 0, smax, torch.ones_like(smax)).float()
        t = (s / den).clamp(0.0, 1.0)
        grid = torch.tensor(vals, device=s.device, dtype=torch.float16).float()
        mid = 0.5 * (grid[1:] + grid[:-1])
        idx = torch.bucketize(t.contiguous(), mid)
        return grid[idx] * smax.float()

    return fn


# ======================================================================================
# Lever 5: Joint EM-learned GL(2, R) Matrix Dictionary + Orbit-K-Means Spinor Codebook
# (100% synthetic N(0,1) 64-pair groups - ZERO real-model leakage!)
# ======================================================================================

def make_o2_32(dev):
    return SC.make_o2(16, dev)  # 16 angles x 2 refl = 32


def make_gl2_32(dev):
    # 8 angles x 2 refl x {0.88/1.14, 1.14/0.88}? Note refl swaps axes so 8 angles x 2 refl x {1.0, 1.22} = 32
    return SC.make_gl2_o2_squeeze(8, [1.0, 1.22], dev)


def make_gl2_64(dev):
    # 16 angles x 2 refl x {1.0, 1.22} = 64
    return SC.make_gl2_o2_squeeze(16, [1.0, 1.22], dev)


def train_joint_gl2_orbit(k, M_init, dev, learn_M=True, n_groups=20000, group_pairs=64, iters=30, seed=1234):
    """Joint EM over 2D codebook cb [k, 2] AND (optionally) 2x2 matrix dictionary M [A, 2, 2]
    on pure synthetic N(0,1) groups of 64 pairs!"""
    g = torch.Generator(device='cpu').manual_seed(seed)
    X = torch.randn(n_groups, group_pairs, 2, generator=g).to(dev)
    X = X / X.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)

    M = M_init.float().to(dev).clone()
    A = M.shape[0]
    cb = C.gauss_codebook(k, dev).clone()
    cb[:, 0] *= 1.08
    cb[:, 1] *= 0.92

    for it in range(iters):
        cb_a = torch.einsum('aij,kj->aki', M, cb)  # [A, k, 2]
        best_a = torch.empty(n_groups, dtype=torch.long, device=dev)
        best_idx = torch.empty(n_groups, group_pairs, dtype=torch.long, device=dev)
        for g0 in range(0, n_groups, 2048):
            xg = X[g0:g0 + 2048]
            B = xg.shape[0]
            best_e = torch.full((B,), float('inf'), device=dev)
            ba = torch.zeros(B, dtype=torch.long, device=dev)
            bi = torch.zeros(B, group_pairs, dtype=torch.long, device=dev)
            xflat = xg.reshape(-1, 2)
            for a in range(A):
                d = torch.cdist(xflat, cb_a[a])
                dmin, imin = d.min(dim=1)
                eg = (dmin * dmin).reshape(B, group_pairs).sum(dim=1)
                better = eg < best_e
                best_e = torch.where(better, eg, best_e)
                ba = torch.where(better, torch.full_like(ba, a), ba)
                bi = torch.where(better[:, None], imin.reshape(B, group_pairs), bi)
            best_a[g0:g0 + 2048] = ba
            best_idx[g0:g0 + 2048] = bi

        # 1. Exact LS update for cb [k, 2]
        MtM = M.transpose(-1, -2) @ M
        a_flat = best_a[:, None].expand(n_groups, group_pairs).reshape(-1)
        idx_flat = best_idx.reshape(-1)
        x_flat = X.reshape(-1, 2)
        Mtx = torch.einsum('nij,nj->ni', M[a_flat].transpose(-1, -2), x_flat)
        rhs = torch.zeros(k, 2, device=dev).index_add_(0, idx_flat, Mtx)
        lhs = torch.zeros(k, 2, 2, device=dev).index_add_(0, idx_flat, MtM[a_flat])
        cnt = torch.zeros(k, device=dev).index_add_(0, idx_flat, torch.ones_like(idx_flat, dtype=torch.float32))
        cb_new = torch.linalg.solve(lhs + 1e-6 * torch.eye(2, device=dev)[None], rhs[..., None])[..., 0]
        cb = torch.where(cnt[:, None] > 1.0, cb_new, cb)

        # 2. Optional exact LS update for each matrix M_a [2, 2] (min ||M_a c_p - x_p||^2)
        #    Normalize each M_a to unit Frobenius/sqrt(2) so scale stays decoupled from M!
        if learn_M and it >= 3:
            c_flat = cb[idx_flat]  # [N, 2]
            ccT = torch.einsum('ni,nj->nij', c_flat, c_flat)
            xcT = torch.einsum('ni,nj->nij', x_flat, c_flat)
            S_cc = torch.zeros(A, 2, 2, device=dev).index_add_(0, a_flat, ccT)
            S_xc = torch.zeros(A, 2, 2, device=dev).index_add_(0, a_flat, xcT)
            acnt = torch.zeros(A, device=dev).index_add_(0, a_flat, torch.ones_like(a_flat, dtype=torch.float32))
            M_new = torch.linalg.solve(S_cc + 1e-5 * torch.eye(2, device=dev)[None], S_xc.transpose(-1, -2)).transpose(-1, -2)
            # Keep RMS norm of M_a equal to sqrt(2) (matching orthogonal matrix scale)
            mnorm = (M_new.pow(2).sum(dim=(-2, -1), keepdim=True) / 2.0).sqrt().clamp_min(1e-6)
            M_new = M_new / mnorm
            M = torch.where(acnt[:, None, None] > 64.0, M_new, M)

    return cb.half().float(), M.half().float()


# ======================================================================================
# Unified Engine: Levers 1 (2x2 Mahalanobis Block-GPTQ) + 2 (Pair act-order) + 3 (all-k flip + H M_a)
# ======================================================================================

def quant_spinor_advanced(Wr, Hr, Hr_d, codec, grp, cb, damp, M_table, scale_fn,
                          exact_2x2=False, act_order=False,
                          flip_passes=3, flip_all_k=False, refine_m_passes=0):
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gs = K // ng
    gk = grp.to(dev)
    order = torch.argsort(gk, stable=True)
    d = torch.diagonal(Hr, dim1=-2, dim2=-1).clamp_min(1e-12)

    A = M_table.shape[0]
    M_f = M_table.float().to(dev)
    cb_rot = torch.einsum('aij,kj->aki', M_f, cb)  # [A, k, 2]

    # Step 1: Select initial M_a per (E, R, ng) + refine scales on calib H_diag
    v = Wr[:, :, order].reshape(E, R, ng, gs // 2, 2)
    a = d[:, order].reshape(E, 1, ng, gs // 2, 2)
    s = ((a * v * v).sum((-2, -1), keepdim=True) / a.sum((-2, -1), keepdim=True).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
    u = v / s
    u_flat = u.reshape(-1, 2)
    a_pair = a.mean(-1)

    best_err = torch.full((E, R, ng), float('inf'), device=dev)
    best_ai = torch.zeros((E, R, ng), dtype=torch.long, device=dev)
    for ai in range(A):
        ca = cb_rot[ai]
        errs = []
        for c0 in range(0, len(u_flat), 262144):
            ch = u_flat[c0:c0 + 262144]
            idx = torch.cdist(ch, ca).argmin(1)
            errs.append(((ch - ca[idx]) ** 2).sum(-1))
        e_grp = (torch.cat(errs).reshape(E, R, ng, gs // 2) * a_pair).sum(-1)
        better = e_grp < best_err
        best_err = torch.where(better, e_grp, best_err)
        best_ai = torch.where(better, torch.full_like(best_ai, ai), best_ai)

    s_grp = s[..., 0, 0].clone()
    for e in range(E):
        pe, ae, se, aie = v[e], a[e, 0], s_grp[e], best_ai[e]
        c_e = cb_rot[aie]
        for _ in range(3):
            te = pe / se[..., None, None]
            idx = (te[:, :, :, None, :] - c_e[:, :, None, :, :]).pow(2).sum(-1).argmin(-1)
            qe = c_e.gather(2, idx[..., None].expand(R, ng, gs // 2, 2))
            se = (ae * pe * qe).sum((-2, -1)) / (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
            se = se.clamp_min(1e-10)
        s_grp[e] = se
    s_grp = scale_fn(s_grp.clamp_min(1e-10))

    # Step 2: GPTQ (optionally with Lever 2: per-expert pair act-order, and Lever 1: exact 2x2 Mahalanobis OBQ!)
    W = Wr.clone()
    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W[dead[:, None, :].expand_as(W)] = 0
    lam = damp * diag.mean(-1)

    if act_order:
        # Sort PAIRS (2j, 2j+1) per expert in descending Hessian pair energy (pairs stay intact!)
        pair_energy = diag.reshape(E, K // 2, 2).sum(-1)  # [E, K/2]
        perm_p = torch.argsort(pair_energy, dim=-1, descending=True)  # [E, K/2]
        inv_perm_p = torch.argsort(perm_p, dim=-1)
        perm_k = torch.stack([2 * perm_p, 2 * perm_p + 1], dim=-1).reshape(E, K)  # [E, K]
        # Gather W and H in permuted pair order
        W_p = torch.gather(W, 2, perm_k[:, None, :].expand(E, R, K))
        H_p = torch.gather(H, 1, perm_k[:, :, None].expand(E, K, K))
        H_p = torch.gather(H_p, 2, perm_k[:, None, :].expand(E, K, K))
        gk_p = gk[perm_k]  # [E, K]
        U = C.cholesky_upper_inv(H_p, lam)
        del H, H_p
    else:
        W_p = W
        gk_p = gk[None, :].expand(E, K)
        U = C.cholesky_upper_inv(H, lam)
        del H

    codes_p = torch.zeros(E, R, K // 2, dtype=torch.long, device=dev)
    for i1 in range(0, K, 128):
        i2 = min(i1 + 128, K)
        W1 = W_p[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k_pos = i1 + j
            # Group id per expert at position k_pos (identical for j and j+1 since pairs stay in same group!)
            g_id = gk_p[:, k_pos]  # [E]
            sc = s_grp.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]  # [E, R]
            ai_cur = best_ai.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]  # [E, R]
            c_cur = cb_rot[ai_cur]  # [E, R, k, 2]
            w2 = W1[:, :, j:j + 2]  # [E, R, 2]

            if exact_2x2:
                # LEVER 1: Exact 2x2 Schur-complement Mahalanobis OBQ centroid selection!
                # Error energy of choosing q = c_cur * sc:
                #   e0 = (w0 - q0) / u00
                #   e1 = ((w1 - q1) - (u01 / u00) * (w0 - q0)) / u11
                #   cost = e0^2 + e1^2
                u00 = U1[:, j, j][:, None, None]         # [E, 1, 1]
                u01 = U1[:, j, j + 1][:, None, None]
                u11 = U1[:, j + 1, j + 1][:, None, None]
                q_cand = c_cur * sc[:, :, None, None]    # [E, R, k, 2]
                dw0 = w2[:, :, 0:1] - q_cand[:, :, :, 0]  # [E, R, k]
                dw1 = w2[:, :, 1:2] - q_cand[:, :, :, 1]
                e0 = dw0 / u00
                e1 = (dw1 - e0 * u01) / u11
                idx = (e0 * e0 + e1 * e1).argmin(-1)     # [E, R]
            else:
                t = w2 / sc[..., None]
                idx = (t[:, :, None, :] - c_cur).pow(2).sum(-1).argmin(-1)

            codes_p[:, :, k_pos // 2] = idx
            q2 = c_cur.gather(2, idx[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * sc[..., None]
            for c in range(2):
                jj = j + c
                e_vec = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                W1[:, :, jj:] -= e_vec[:, :, None] * U1[:, jj, jj:][:, None, :]
                Err[:, :, jj] = e_vec
            j += 2
        W_p[:, :, i2:] -= Err @ U[:, i1:i2, i2:]

    if act_order:
        codes = torch.gather(codes_p, 2, inv_perm_p[:, None, :].expand(E, R, K // 2))
    else:
        codes = codes_p

    g_pair = gk[0::2]
    def deq_all(cds, sv, aiv):
        return (cb_rot[aiv[:, :, g_pair], cds] * sv[:, :, g_pair, None]).flatten(-2)

    if flip_passes <= 0:
        return deq_all(codes, s_grp, best_ai)

    # Step 3: Exact Hessian-space flip_refine (Lever 3: all-k neighbors + full-Hessian M_a re-selection!)
    k_cb = len(cb)
    if not flip_all_k:
        d_cb = torch.cdist(cb, cb)
        d_cb.fill_diagonal_(float('inf'))
        nbr = d_cb.topk(min(4, k_cb - 1), largest=False).indices  # [k, 4]
    gl = gk.tolist()
    T = Wr @ Hr_d
    idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]

    for p_it in range(flip_passes):
        # Optional: full-Hessian M_a group-transform re-selection BEFORE pair flips
        if p_it < refine_m_passes and A > 1:
            Wh_cur = deq_all(codes, s_grp, best_ai)
            Rm_g = Wh_cur @ Hr_d - T
            for g in range(ng):
                ig = idx_g[g]
                pair_idx = ig[0::2] // 2
                Hg_sub = Hr_d[:, ig][:, :, ig]
                wg_old = Wh_cur[:, :, ig]
                hd = torch.diagonal(Hg_sub, dim1=-2, dim2=-1).clamp_min(1e-12)
                wt = (wg_old - Rm_g[:, :, ig] / hd[:, None, :]).reshape(E, R, gs // 2, 2)
                sc_g = s_grp[:, :, g]
                best_dE = torch.zeros(E, R, device=dev)
                best_ai_g = best_ai[:, :, g].clone()
                best_cds_g = codes[:, :, pair_idx].clone()
                best_wg_new = wg_old
                for ai in range(A):
                    ca = cb_rot[ai]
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

        # Pair flips
        Rm = deq_all(codes, s_grp, best_ai) @ Hr_d - T
        for j in range(K // 2):
            c0 = 2 * j
            g_id = gl[c0]
            cur = codes[:, :, j]
            ai_g = best_ai[:, :, g_id]
            c_cur_v = cb_rot[ai_g, cur][:, :, None, :]  # [E, R, 1, 2]
            if flip_all_k:
                c_cand = cb_rot[ai_g]  # [E, R, k, 2] — ALL centroids!
                dl = (c_cand - c_cur_v) * s_grp[:, :, g_id, None, None]
                Hb = Hr_d[:, c0:c0 + 2, c0:c0 + 2]
                dE = 2 * (dl * Rm[:, :, None, c0:c0 + 2]).sum(-1) + torch.einsum('erci,eij,ercj->erc', dl, Hb, dl)
                best, bi = dE.min(-1)
                acc = best < -1e-12
                if acc.any():
                    step = dl.gather(2, bi[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * acc[..., None]
                    Rm += step @ Hr_d[:, c0:c0 + 2, :]
                    codes[:, :, j] = torch.where(acc, bi, cur)
            else:
                cand = nbr[cur]
                c_cand = cb_rot[ai_g[:, :, None], cand]
                dl = (c_cand - c_cur_v) * s_grp[:, :, g_id, None, None]
                Hb = Hr_d[:, c0:c0 + 2, c0:c0 + 2]
                dE = 2 * (dl * Rm[:, :, None, c0:c0 + 2]).sum(-1) + torch.einsum('erci,eij,ercj->erc', dl, Hb, dl)
                best, bi = dE.min(-1)
                acc = best < 0
                if acc.any():
                    step = dl.gather(2, bi[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * acc[..., None]
                    Rm += step @ Hr_d[:, c0:c0 + 2, :]
                    codes[:, :, j] = torch.where(acc, cand.gather(2, bi[..., None])[..., 0], cur)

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

    # Pre-train synthetic Joint-EM Spinor dictionaries + Orbit-K-Means codebooks (ZERO real data!)
    t0 = time.time()
    M_id = SC.make_so2(1, dev)
    M_o2_16 = SC.make_o2(8, dev)
    M_o2_32 = make_o2_32(dev)
    M_gl2_32_init = make_gl2_32(dev)
    M_gl2_64_init = make_gl2_64(dev)

    trained = {}
    for codec in ('pv2', 'pv25', 'pv3'):
        k = C.PV_K[codec]
        trained[(codec, 'o2_16')] = train_joint_gl2_orbit(k, M_o2_16, dev, learn_M=False)
        trained[(codec, 'gl2_16')] = train_joint_gl2_orbit(k, M_o2_16, dev, learn_M=True)
        trained[(codec, 'o2_32')] = train_joint_gl2_orbit(k, M_o2_32, dev, learn_M=False)
        trained[(codec, 'gl2_32')] = train_joint_gl2_orbit(k, M_gl2_32_init, dev, learn_M=True)
        trained[(codec, 'gl2_64')] = train_joint_gl2_orbit(k, M_gl2_64_init, dev, learn_M=True)
    print(f'Trained all synthetic Joint-EM GL(2) + Orbit-K-Means codebooks in {time.time() - t0:.1f}s')

    sc8 = make_tight_scale_fn(8)
    sc4 = make_tight_scale_fn(4)
    sc3 = make_tight_scale_fn(3)
    sc2 = make_tight_scale_fn(2)

    # Clean progressive ablation ladder (every single config = 0.000 extra bytes!)
    configs = [
        # --- Zero-shader-change pure-math ablations on production 8s+0p ---
        ('0_prod_8s0p',       'gauss',  None,    sc8, False, False, 3, False, 0),
        ('1_2x2mahal_0sh',    'gauss',  None,    sc8, True,  False, 3, False, 0),
        ('2_actord_0sh',      'gauss',  None,    sc8, True,  True,  3, False, 0),
        ('3_allk_flip_0sh',   'gauss',  None,    sc8, True,  True,  5, True,  0),
        # --- Spinor u8 (0 extra bytes!) + Levers 1-5 ---
        ('4_4s_O2_16_orb',    'o2_16',  'o2_16', sc4, True,  True,  5, True,  1),
        ('5_4s_GL2_16_em',    'gl2_16', 'gl2_16',sc4, True,  True,  5, True,  1),
        ('6_3s_O2_32_orb',    'o2_32',  'o2_32', sc3, True,  True,  5, True,  1),
        ('7_3s_GL2_32_em',    'gl2_32', 'gl2_32',sc3, True,  True,  5, True,  1),
        ('8_2s_GL2_64_em',    'gl2_64', 'gl2_64',sc2, True,  True,  5, True,  1),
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
                t_c = time.time()
                for name, cb_k, m_k, s_fn, ex2, ao, fp, ak, rm in configs:
                    if cb_k == 'gauss':
                        cb_use, M_use = cb_g, M_id
                    else:
                        cb_use, M_use = trained[(codec, cb_k)]
                    Qf = quant_spinor_advanced(
                        Wr, Hr, Hr_d, codec, grp, cb_use, damp, M_use, s_fn,
                        exact_2x2=ex2, act_order=ao, flip_passes=fp, flip_all_k=ak, refine_m_passes=rm
                    )
                    err = S.eval_heldout(W3, S.unrot_block32(Qf, H32, s_sign), Xe, dev)
                    row[name] = err
                all_res[L][f'{proj}.{codec}'] = row
                b = row['0_prod_8s0p']
                best_n = min(row, key=row.get)
                dt = time.time() - t_c
                print(f'L{L} {proj:7} {codec:4} ({dt:4.1f}s) | prod={b:.5f} | '
                      + ' | '.join(f'{n[2:]}:{100*(row[n]-b)/b:+.2f}%' for n in
                                   ('1_2x2mahal_0sh', '2_actord_0sh', '3_allk_flip_0sh',
                                    '4_4s_O2_16_orb', '5_4s_GL2_16_em', '6_3s_O2_32_orb',
                                    '7_3s_GL2_32_em', '8_2s_GL2_64_em'))
                      + f'  ==> BEST: {best_n} ({row[best_n]:.5f}, {100*(row[best_n]-b)/b:+.2f}%)')

    with open(OUT_JSON, 'w') as f:
        json.dump(all_res, f, indent=2)
    print(f'Saved to {OUT_JSON}')


if __name__ == '__main__':
    main()
