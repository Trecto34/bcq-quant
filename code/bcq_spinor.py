"""BCQ v4 (Spinor pair-VQ, `2s_GL2_64_safe`): same bytes as v3 u8, better codes. bcq_quant.py gptq --format v4 uses this.

Pair codecs (pv2/pv25/pv3): the u8 group byte holds a 2-bit scale step (bits 0-1, SC2_GRID * s_row) and a 6-bit index into
64 fixed 2x2 matrices (bits 2-7; 0 = dead group, 1 = 0.48 I tail). nf4b keeps the v3 format with a better search.
Trunk and lm_head are v3. Origin: experiments/spinor-bcq-v4 (Candidate B).
"""
import os

import torch

import bcq_codecs as C

TABLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recipes', 'spinor_v4_gl2_64_safe_tables.pt')
FORMAT = 'spinor_v4_2s_gl2_64'   # pk['meta']['format'] of a v4 entry
SC2_GRID = (0.65, 0.79, 0.90, 1.00)
TAIL_MULT = 0.48


def load_spinor_tables(dev):
    assert os.path.exists(TABLES_PATH), f'Missing Spinor tables at {TABLES_PATH}'
    d = torch.load(TABLES_PATH, weights_only=False)
    return {k: (v[0].to(dev).half().float(), v[1].to(dev).half().float()) for k, v in d.items()}


def dequant_spinor_v4_rotated(codes_u8, u8_bytes, s_row_f16, cb_f16, M64_f16, grp):
    """Exact decoder in the WHT-32 rotated basis purely from saved packed v4 tensors.
    codes_u8: [E, R, K/2] uint8
    u8_bytes: [E, R, ng] uint8  (bits 0..1 = sc_idx in SC2_GRID, bits 2..7 = ai in 0..63)
    s_row_f16: [E, R] float16
    cb_f16: [k, 2] float16
    M64_f16: [64, 2, 2] float16
    grp: [K] long (xcoal group ids)
    Returns Q_rot [E, R, K] float32.
    """
    dev = codes_u8.device
    cb = cb_f16.to(dev).half().float()
    M64 = M64_f16.to(dev).half().float()
    cb_all = torch.einsum('aij,kj->aki', M64, cb)                 # [64, k, 2]
    grid = torch.tensor(SC2_GRID, device=dev, dtype=torch.float16).float()

    u8_l = u8_bytes.to(dev, dtype=torch.long)
    sc_idx = u8_l & 3
    ai = u8_l >> 2                                                # [E, R, ng]
    s_row = s_row_f16.to(dev).half().float()                      # [E, R]
    s_grp = grid[sc_idx] * s_row[..., None]                       # [E, R, ng]
    s_grp = torch.where((ai == 0) | (s_row[..., None] <= 0), torch.zeros_like(s_grp), s_grp)

    g_pair = grp.to(dev)[0::2]                                    # [K/2]
    E, R, half_k = codes_u8.shape
    out = torch.empty((E, R, half_k * 2), device=dev, dtype=torch.float32)
    for e in range(E):
        ai_e = ai[e][:, g_pair]
        cd_e = codes_u8[e].to(dev, dtype=torch.long)
        vals_e = cb_all[ai_e, cd_e]                               # [R, K/2, 2]
        out[e] = (vals_e * s_grp[e][:, g_pair, None]).flatten(-2)
    return out


def dequant_spinor_v4_entry(pk, dev):
    """Exact decoder from a saved packed dict `pk` in layerXX.pt back into the original (unrotated) basis."""
    m = pk['meta']
    K = m['shape'][-1]
    grp = C.xcoal_groups(K, m['codec'])
    Q_rot = dequant_spinor_v4_rotated(
        pk['codes'].to(dev), pk['u8_bytes'].to(dev), pk['s_row'].to(dev),
        pk['codebook'].to(dev), pk['M64'].to(dev), grp
    )
    if m.get('rotate', False):
        s = C.signs(K, m['seed'], dev)
        return C.unrot(Q_rot, s)
    return Q_rot


def snap_sc2(s_raw, best_ai, grid, mid):
    """Snap s_raw [E, R, ng] to exact 2-bit tight grid [0.65, 0.79, 0.90, 1.00] * s_row (f16).
    Returns (s_grp [E,R,ng] f32, sc_idx [E,R,ng] long, s_row [E,R] f16)."""
    s_row = s_raw.amax(-1, keepdim=True).half()                   # [E, R, 1] f16
    den = torch.where(s_row > 0, s_row, torch.ones_like(s_row)).float()
    t = (s_raw / den).clamp(0.0, 1.0)
    sc_idx = torch.bucketize(t.contiguous(), mid)                 # [E, R, ng] in 0..3
    s_grp = grid[sc_idx] * s_row.float()
    dead = (best_ai == 0) | (s_row <= 0)
    s_grp = torch.where(dead, torch.zeros_like(s_grp), s_grp)
    sc_idx = torch.where(dead, torch.zeros_like(sc_idx), sc_idx)
    return s_grp, sc_idx, s_row[..., 0]


def quant_spinor_v4_batch(Wr, Hr, codec, grp, cb, M64, damp, is_down=False, flip_passes=2):
    """Exact Spinor-BCQ v4 quantizer (fixed M[1] scale init, uniform flip_passes, exact u8 packing)."""
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gs = K // ng
    gk = grp.to(dev)
    order = torch.argsort(gk, stable=True)

    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W = Wr.clone()
    W[dead[:, None, :].expand_as(W)] = 0.0

    cb_f = cb.half().float()
    M64_f = M64.half().float()
    cb_all = torch.einsum('aij,kj->aki', M64_f, cb_f)             # [64, k, 2]
    cb_main = cb_all[2:]                                          # [62, k, 2]
    k_cb = cb_f.shape[0]
    grid = torch.tensor(SC2_GRID, device=dev, dtype=torch.float16).float()
    mid = 0.5 * (grid[1:] + grid[:-1])

    # Step 1: Initial RMS scales & tail/dead detection
    v = W[:, :, order].reshape(E, R, ng, gs // 2, 2)
    a = diag[:, order].reshape(E, 1, ng, gs // 2, 2)
    s_init = ((a * v * v).sum((-2, -1), keepdim=True) / a.sum((-2, -1), keepdim=True).clamp_min(1e-30)).sqrt()
    smax = s_init.amax(dim=2, keepdim=True)
    rel = s_init / smax.clamp_min(1e-12)
    is_dead_g = (s_init[..., 0, 0] <= 1e-9) | (smax[..., 0, 0] <= 1e-9)
    is_tail_g = (~is_dead_g) & (rel[..., 0, 0] < 0.56)

    u = v / s_init.clamp_min(1e-10)
    a_pair = a.mean(-1)

    # Pick best M_a in 2..63 via row-chunked batched GEMM (peak temp <= 128 MB)
    cb_m_flat = cb_main.reshape(62 * k_cb, 2)
    cb_m_n2 = cb_m_flat.pow(2).sum(-1)
    cb_m_T = (-2.0 * cb_m_flat).T.contiguous()
    best_ai = torch.empty((E, R, ng), dtype=torch.long, device=dev)
    pairs_per_row = ng * (gs // 2)
    max_pairs = max(pairs_per_row, int(32_000_000 // (62 * k_cb)))
    r_step = max(1, min(R, max_pairs // pairs_per_row))
    for e in range(E):
        ae = a_pair[e, 0]
        for r0 in range(0, R, r_step):
            r1 = min(R, r0 + r_step)
            uc = u[e, r0:r1].reshape(-1, 2)
            un2 = uc.pow(2).sum(-1, keepdim=True)
            d2 = (uc @ cb_m_T + cb_m_n2[None, :] + un2).view(r1 - r0, ng, gs // 2, 62, k_cb)
            best_ai[e, r0:r1] = (d2.amin(dim=-1) * ae[None, :, :, None]).sum(dim=2).argmin(dim=-1) + 2
            del uc, un2, d2

    best_ai = torch.where(is_tail_g, torch.ones_like(best_ai), best_ai)
    best_ai = torch.where(is_dead_g, torch.zeros_like(best_ai), best_ai)

    # FIXED M[1] init: cb_all[1] already carries TAIL_MULT (0.48), so divide s_init by TAIL_MULT for best_ai == 1!
    s_grp = torch.where(best_ai == 1, s_init[..., 0, 0] / TAIL_MULT, s_init[..., 0, 0]).clamp_min(1e-10).clone()
    cb_all_n2 = cb_all.pow(2).sum(-1)
    for e in range(E):
        pe, ae, se, aie = v[e], a[e, 0], s_grp[e], best_ai[e]
        c_e = cb_all[aie]
        cn2 = cb_all_n2[aie]
        te = pe / se[..., None, None]
        idx = (cn2[:, :, None, :] - 2.0 * torch.matmul(te, c_e.transpose(-1, -2))).argmin(-1)
        qe = c_e.gather(2, idx[..., None].expand(R, ng, gs // 2, 2))
        num = (ae * pe * qe).sum((-2, -1))
        den = (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
        s_grp[e] = torch.where(aie > 0, (num / den).clamp_min(1e-10), torch.zeros_like(se))

    s_grp, sc_idx, s_row = snap_sc2(s_grp, best_ai, grid, mid)
    del v, a, s_init, smax, rel, is_dead_g, is_tail_g, u, a_pair, cb_m_flat, cb_m_n2, cb_m_T, cb_all_n2

    # Step 2: Exact 2x2 Mahalanobis Block-GPTQ (+ down_proj pair act-order)
    lam = damp * diag.mean(-1)
    Hr_d = H + torch.diag_embed(lam[:, None].expand(E, K))

    if is_down:
        pair_e = diag.reshape(E, K // 2, 2).sum(-1)
        perm_p = torch.argsort(pair_e, dim=-1, descending=True)
        inv_perm_p = torch.argsort(perm_p, dim=-1)
        perm_k = torch.stack([2 * perm_p, 2 * perm_p + 1], dim=-1).reshape(E, K)
        W_p = torch.gather(W, 2, perm_k[:, None, :].expand(E, R, K))
        H_p = torch.gather(torch.gather(H, 1, perm_k[:, :, None].expand(E, K, K)), 2, perm_k[:, None, :].expand(E, K, K))
        gk_p = gk[perm_k]
        U = C.cholesky_upper_inv(H_p, lam)
        del H, H_p
    else:
        W_p = W
        gk_p = gk[None, :].expand(E, K)
        U = C.cholesky_upper_inv(H, lam)
        del H

    codes_p = torch.zeros(E, R, K // 2, dtype=torch.long, device=dev)
    cb_cache = {}
    gk_list = gk.tolist() if not is_down else None
    for i1 in range(0, K, 128):
        i2 = min(i1 + 128, K)
        W1 = W_p[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k_pos = i1 + j
            if not is_down:
                g_id = gk_list[k_pos]
                sc = s_grp[:, :, g_id]
                c_cur = cb_cache.get(g_id)
                if c_cur is None:
                    c_cur = cb_all[best_ai[:, :, g_id]]
                    cb_cache[g_id] = c_cur
            else:
                g_id = gk_p[:, k_pos]
                sc = s_grp.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
                ai_cur = best_ai.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
                c_cur = cb_all[ai_cur]

            inv_sc = torch.where(sc > 0, 1.0 / sc.clamp_min(1e-12), torch.zeros_like(sc))
            t0 = W1[:, :, j:j + 1] * inv_sc[:, :, None]
            t1 = W1[:, :, j + 1:j + 2] * inv_sc[:, :, None]
            u00 = U1[:, j, j][:, None, None]
            u01_r = (U1[:, j, j + 1] / U1[:, j, j])[:, None, None]
            u11 = U1[:, j + 1, j + 1][:, None, None]
            dt0 = t0 - c_cur[..., 0]
            dt1 = t1 - c_cur[..., 1]
            e0 = dt0 / u00
            e1 = (dt1 - dt0 * u01_r) / u11
            idx = (e0 * e0 + e1 * e1).argmin(-1)

            codes_p[:, :, k_pos // 2] = idx
            q2 = c_cur.gather(2, idx[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * sc[..., None]
            for c in range(2):
                jj = j + c
                e_vec = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                W1[:, :, jj:] -= e_vec[:, :, None] * U1[:, jj, jj:][:, None, :]
                Err[:, :, jj] = e_vec
            j += 2
        W_p[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    cb_cache.clear()

    codes = torch.gather(codes_p, 2, inv_perm_p[:, None, :].expand(E, R, K // 2)) if is_down else codes_p
    del U, W, W_p, gk_p
    if is_down:
        del codes_p, inv_perm_p, perm_p, perm_k, pair_e

    g_pair = gk[0::2]
    def deq_cur(cds, sv, aiv):
        out_q = torch.empty((E, R, K), device=dev, dtype=torch.float32)
        for e in range(E):
            out_q[e] = (cb_all[aiv[e][:, g_pair], cds[e]] * sv[e][:, g_pair, None]).flatten(-2)
        return out_q

    # Step 3: Uniform group-hoisted flip_refine + exact 2-bit tight scale refit
    if flip_passes > 0:
        d_cb = torch.cdist(cb_f, cb_f)
        d_cb.fill_diagonal_(float('inf'))
        nn_k = min(4, k_cb - 1)
        nbr = d_cb.topk(nn_k, largest=False).indices
        cb_nbr = cb_all[:, nbr]
        T = Wr @ Hr_d
        idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]
        pair_g = [ig[0::2] // 2 for ig in idx_g]
        for _ in range(flip_passes):
            Rm = deq_cur(codes, s_grp, best_ai) @ Hr_d - T
            for g in range(ng):
                ai_g = best_ai[:, :, g]
                sc_g = s_grp[:, :, g, None]
                cg_cur_tab = cb_all[ai_g]
                cg_nbr_tab = cb_nbr[ai_g]
                for j in pair_g[g].tolist():
                    c0 = 2 * j
                    cur = codes[:, :, j]
                    c_cur_v = cg_cur_tab.gather(2, cur[:, :, None, None].expand(E, R, 1, 2))
                    c_cand = cg_nbr_tab.gather(2, cur[:, :, None, None, None].expand(E, R, 1, nn_k, 2))[:, :, 0]
                    d0 = (c_cand[..., 0] - c_cur_v[..., 0]) * sc_g
                    d1 = (c_cand[..., 1] - c_cur_v[..., 1]) * sc_g
                    r0, r1 = Rm[:, :, c0:c0 + 1], Rm[:, :, c0 + 1:c0 + 2]
                    h00 = Hr_d[:, c0, c0][:, None, None]
                    h01 = Hr_d[:, c0, c0 + 1][:, None, None]
                    h11 = Hr_d[:, c0 + 1, c0 + 1][:, None, None]
                    dE = 2.0 * (d0 * r0 + d1 * r1) + d0 * d0 * h00 + 2.0 * d0 * d1 * h01 + d1 * d1 * h11
                    best, bi = dE.min(-1)
                    acc = best < -1e-12
                    if acc.any():
                        bi_u = bi[:, :, None]
                        s0 = d0.gather(2, bi_u)[:, :, 0] * acc
                        s1 = d1.gather(2, bi_u)[:, :, 0] * acc
                        Rm += torch.stack([s0, s1], dim=-1) @ Hr_d[:, c0:c0 + 2, :]
                        codes[:, :, j] = torch.where(acc, nbr[cur].gather(2, bi_u)[..., 0], cur)
                del cg_cur_tab, cg_nbr_tab
            del Rm
            # Refit scales in exact 2-bit tight grid & update (s_grp, sc_idx, s_row) atomically per row
            Q_un = torch.empty((E, R, K), device=dev, dtype=torch.float32)
            for e in range(E):
                Q_un[e] = cb_all[best_ai[e][:, g_pair], codes[e]].flatten(-2)
            A_m = Q_un.new_zeros(E, R, ng, ng)
            c_v = Q_un.new_zeros(E, R, ng)
            for g, ig in enumerate(idx_g):
                Pm = Q_un[..., ig] @ Hr_d[:, ig, :]
                for g2, ig2 in enumerate(idx_g):
                    A_m[..., g, g2] = (Pm[..., ig2] * Q_un[..., ig2]).sum(-1)
                c_v[..., g] = (Q_un[..., ig] * T[..., ig]).sum(-1)
                del Pm
            del Q_un
            A_m = 0.5 * (A_m + A_m.transpose(-1, -2))
            s_ls = torch.linalg.solve_ex(A_m, c_v[..., None])[0][..., 0].clamp_min(1e-10)
            s_new, sc_idx_new, s_row_new = snap_sc2(s_ls, best_ai, grid, mid)
            en = lambda sv: (sv[..., None, :] @ A_m @ sv[..., :, None])[..., 0, 0] - 2 * (sv * c_v).sum(-1)
            ok = torch.isfinite(s_new).all(-1) & (s_new >= 0).all(-1) & (en(s_new) < en(s_grp))
            s_grp = torch.where(ok[..., None], s_new, s_grp)
            sc_idx = torch.where(ok[..., None], sc_idx_new, sc_idx)
            s_row = torch.where(ok, s_row_new, s_row)
            del A_m, c_v, s_ls, s_new, sc_idx_new, s_row_new, ok
        del T, cb_nbr, nbr, d_cb
    del Hr_d

    codes_u8 = codes.to(torch.uint8)
    del codes
    u8_bytes = ((best_ai << 2) | sc_idx).to(torch.uint8)
    del best_ai, sc_idx
    # Reconstruct Q directly through the exact decoder function -> 0.00e+00 parity with eval6 by construction!
    Q = dequant_spinor_v4_rotated(codes_u8, u8_bytes, s_row, cb_f.half(), M64_f.half(), grp)
    return Q, codes_u8, u8_bytes, s_row, s_grp.half()


def quant_v3_nf4_batch(Wr, Hr, grp, damp, is_down=False, flip_passes=2):
    """Exact BCQ v3 nf4b with u8_scales + down act-order + 1D neighbor flip_refine (+-1 level)."""
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gk = grp.to(dev)
    NF4 = C.NF4.to(dev)
    NF4_MID = 0.5 * (NF4[1:] + NF4[:-1])

    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W = Wr.clone()
    W[dead[:, None, :].expand_as(W)] = 0.0

    s_grp = C.u8_scales(C.group_scales(W, 'nf4b', gk, diag.clone()))
    lam = damp * diag.mean(-1)
    Hr_d = H + torch.diag_embed(lam[:, None].expand(E, K))

    if is_down:
        perm_k = torch.argsort(diag, dim=-1, descending=True)
        inv_perm_k = torch.argsort(perm_k, dim=-1)
        W_p = torch.gather(W, 2, perm_k[:, None, :].expand(E, R, K))
        H_p = torch.gather(torch.gather(H, 1, perm_k[:, :, None].expand(E, K, K)), 2, perm_k[:, None, :].expand(E, K, K))
        gk_p = gk[perm_k]
        U = C.cholesky_upper_inv(H_p, lam)
        del H, H_p
    else:
        W_p = W
        gk_p = gk[None, :].expand(E, K)
        U = C.cholesky_upper_inv(H, lam)
        del H

    codes_p = torch.zeros(E, R, K, dtype=torch.long, device=dev)
    gk_list = gk.tolist() if not is_down else None
    for i1 in range(0, K, 128):
        i2 = min(i1 + 128, K)
        W1 = W_p[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        for j in range(i2 - i1):
            k_pos = i1 + j
            if not is_down:
                sc = s_grp[:, :, gk_list[k_pos]]
            else:
                g_id = gk_p[:, k_pos]
                sc = s_grp.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
            inv_sc = torch.where(sc > 0, 1.0 / sc.clamp_min(1e-12), torch.zeros_like(sc))
            idx = torch.bucketize((W1[:, :, j] * inv_sc).contiguous(), NF4_MID)
            q = NF4[idx] * sc
            codes_p[:, :, k_pos] = idx
            e_vec = (W1[:, :, j] - q) / U1[:, j, j][:, None]
            W1[:, :, j:] -= e_vec[:, :, None] * U1[:, j, j:][:, None, :]
            Err[:, :, j] = e_vec
        W_p[:, :, i2:] -= Err @ U[:, i1:i2, i2:]

    codes = torch.gather(codes_p, 2, inv_perm_k[:, None, :].expand(E, R, K)) if is_down else codes_p
    del U

    # Fast 1D coordinate descent (+-1 NF4 level) + exact u8_scales refit
    if flip_passes > 0:
        gl = gk.tolist()
        T = Wr @ Hr_d
        idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]
        for _ in range(flip_passes):
            Rm = (NF4[codes] * s_grp[..., gk]) @ Hr_d - T
            for k_pos in range(K):
                g_id = gl[k_pos]
                cur = codes[:, :, k_pos]
                sc_k = s_grp[:, :, g_id]
                hkk = Hr_d[:, k_pos, k_pos][:, None]
                rk = Rm[:, :, k_pos]
                # Try cur-1 and cur+1
                c_lo = (cur - 1).clamp(0, 15)
                c_hi = (cur + 1).clamp(0, 15)
                v_cur = NF4[cur]
                d_lo = (NF4[c_lo] - v_cur) * sc_k
                d_hi = (NF4[c_hi] - v_cur) * sc_k
                e_lo = 2.0 * d_lo * rk + d_lo * d_lo * hkk
                e_hi = 2.0 * d_hi * rk + d_hi * d_hi * hkk
                use_lo = (e_lo < -1e-12) & (e_lo <= e_hi)
                use_hi = (e_hi < -1e-12) & (e_hi < e_lo)
                acc = use_lo | use_hi
                if acc.any():
                    step = torch.where(use_lo, d_lo, torch.where(use_hi, d_hi, torch.zeros_like(d_lo)))
                    Rm += step[:, :, None] * Hr_d[:, k_pos:k_pos + 1, :]
                    codes[:, :, k_pos] = torch.where(use_lo, c_lo, torch.where(use_hi, c_hi, cur))
            # Exact u8_scales refit
            Q_un = NF4[codes]
            A_m = Q_un.new_zeros(E, R, ng, ng)
            c_v = Q_un.new_zeros(E, R, ng)
            for g, ig in enumerate(idx_g):
                Pm = Q_un[..., ig] @ Hr_d[:, ig, :]
                for g2, ig2 in enumerate(idx_g):
                    A_m[..., g, g2] = (Pm[..., ig2] * Q_un[..., ig2]).sum(-1)
                c_v[..., g] = (Q_un[..., ig] * T[..., ig]).sum(-1)
            A_m = 0.5 * (A_m + A_m.transpose(-1, -2))
            s_ls = torch.linalg.solve_ex(A_m, c_v[..., None])[0][..., 0].clamp_min(1e-10)
            s_new = C.u8_scales(s_ls)
            en = lambda sv: (sv[..., None, :] @ A_m @ sv[..., :, None])[..., 0, 0] - 2 * (sv * c_v).sum(-1)
            ok = torch.isfinite(s_new).all(-1) & (s_new >= 0).all(-1) & (en(s_new) < en(s_grp))
            s_grp = torch.where(ok[..., None], s_new, s_grp)

    Q = NF4[codes] * s_grp[..., gk]
    return Q, codes.to(torch.uint8), s_grp.half()


# Highest normal relative weight error: 0.351 / 0.249 / 0.182 / 0.108 / 0.021 (all 40 layers of the Deckard fine-tune)
MAX_REL_ERR = {'pv2': 0.5, 'pv25': 0.36, 'pv3': 0.27, 'nf4b': 0.17, 'q8r': 0.05}


def redo_if_broken(quant_tensor, tries=3):
    """Run quant_tensor again when an expert comes back broken. A one-time GPU fault in one expert (Deckard layer 8, expert 81: error 2069
    instead of 0.1; the same input was good in the next run) took the KL of the whole model from 0.02 to 0.26, with no message."""
    def checked(W3, codec, *args, **kw):
        for t in range(tries):
            out, pk = quant_tensor(W3, codec, *args, **kw)
            err = [((o.float() - w.float()).norm() / w.float().norm().clamp_min(1e-12)).item() if w.any() else 0.0 for o, w in zip(out, W3)]
            bad = {i: e for i, e in enumerate(err) if not e < MAX_REL_ERR.get(codec, float('inf'))}
            if not bad:
                return out, pk
            print(f'BROKEN {codec} result, try {t + 1} of {tries}, row: error {bad}', flush=True)
        raise RuntimeError(f'{codec}: weight error still too high after {tries} tries: {bad}')
    return checked


def make_quant_tensor(orig_quant_tensor, layer_seed, flip_passes=2):
    """bcq_quant.quant_tensor replacement: v4 for rotated experts with a Hessian, orig_quant_tensor for the rest."""
    spinor_tables = load_spinor_tables('cuda')

    def quant_tensor_v4(W3, codec, rotate, L, H=None, cb=None, damp=0.08,
                        Htq=None, alpha=0.0, qronos_retract_on=False, qronos_alpha=1.0,
                        cholesky_fp64=False, cholesky_fp64_device='cpu'):
        if codec not in (*C.PV_K, 'nf4b') or not rotate or H is None:
            return orig_quant_tensor(W3, codec, rotate, L, H=H, cb=cb, damp=damp, Htq=Htq, alpha=alpha,
                                     qronos_retract_on=qronos_retract_on, qronos_alpha=qronos_alpha,
                                     cholesky_fp64=cholesky_fp64, cholesky_fp64_device=cholesky_fp64_device)
        E, R, K = W3.shape
        is_down = (K == 512)
        s = C.signs(K, layer_seed(L, K), W3.device)
        grp = C.xcoal_groups(K, codec)
        out = torch.empty_like(W3)
        damp_t = torch.as_tensor(damp, device=W3.device, dtype=torch.float32)
        bs = max(1, min(E, 8 if K == 2048 else 16))

        if codec in C.PV_K:
            cb_sp, M64_sp = spinor_tables[codec]
            packed = {'codes': [], 'u8_bytes': [], 's_row': [], 'scales': []}
            for e0 in range(0, E, bs):
                W = C.rot(W3[e0:e0 + bs].float(), s)
                Hb = C.rot_hessian(H[e0:e0 + bs], s)
                db = damp_t if damp_t.ndim == 0 else damp_t[e0:e0 + bs]
                Q, codes_u8, u8_b, s_row, sc_h = quant_spinor_v4_batch(
                    W, Hb, codec, grp, cb_sp, M64_sp, db, is_down=is_down, flip_passes=flip_passes
                )
                out[e0:e0 + bs] = C.unrot(Q, s).to(W3.dtype)
                packed['codes'].append(codes_u8.cpu())
                packed['u8_bytes'].append(u8_b.cpu())
                packed['s_row'].append(s_row.cpu())
                packed['scales'].append(sc_h.cpu())
                del W, Hb, Q, codes_u8, u8_b, s_row, sc_h
            torch.cuda.empty_cache()
            packed = {k: torch.cat(v) for k, v in packed.items()}
            packed['codebook'] = cb_sp.half().cpu()
            packed['M64'] = M64_sp.half().cpu()
            packed['meta'] = {
                'codec': codec, 'rotate': rotate, 'seed': layer_seed(L, K), 'shape': [E, R, K],
                'format': FORMAT, 'sc2_grid': list(SC2_GRID),
            }
            return out, packed
        else:
            # nf4b: v3 format, better search (act-order + flip)
            packed = {'codes': [], 'scales': []}
            for e0 in range(0, E, bs):
                W = C.rot(W3[e0:e0 + bs].float(), s)
                Hb = C.rot_hessian(H[e0:e0 + bs], s)
                db = damp_t if damp_t.ndim == 0 else damp_t[e0:e0 + bs]
                Q, codes_u8, sc_h = quant_v3_nf4_batch(W, Hb, grp, db, is_down=is_down, flip_passes=flip_passes)
                out[e0:e0 + bs] = C.unrot(Q, s).to(W3.dtype)
                packed['codes'].append(codes_u8.cpu())
                packed['scales'].append(sc_h.cpu())
                del W, Hb, Q, codes_u8, sc_h
            torch.cuda.empty_cache()
            packed = {k: torch.cat(v) for k, v in packed.items()}
            packed['meta'] = {'codec': codec, 'rotate': rotate, 'seed': layer_seed(L, K), 'shape': [E, R, K]}
            return out, packed

    return redo_if_broken(quant_tensor_v4)
