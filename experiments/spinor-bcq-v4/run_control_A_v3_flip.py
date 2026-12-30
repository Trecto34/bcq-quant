#!/usr/bin/env python3
"""Control A (uniform 40L, ZERO shader changes, 100% existing BCQ v3 format + PreonStar compatible):

Exact production BCQ-M allocation (alloc_v4b_step23r_12p43g.json, 12.43 GiB) with:
  - Standard v3 WHT-32 + fixed gauss_codebook (pv2/pv25/pv3) + NF4 (nf4b) + exact u8_scales BEFORE GPTQ
  - Exact 2x2 Mahalanobis Block-GPTQ on pv2/pv25/pv3
  - Pair act-order on down_proj ONLY (for pv2/pv25/pv3/nf4b; OFF on gate_up_proj)
  - Uniform 2-pass Hessian-space flip_refine + exact u8_scales refit on ALL 40 layers (pv2/pv25/pv3 + nf4b)
  - Saves full packable layer00.pt..layer39.pt + head.pt + kld.json for immediate eval6 & bcq_pack.py!
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, '/home/trecto/bcq-quant/code')
import bcq_codecs as C  # noqa: E402
import bcq_quant as BQ  # noqa: E402


def quant_v3_pv_batch(Wr, Hr, codec, grp, cb, damp, is_down=False, flip_passes=2):
    """Exact BCQ v3 pair-VQ with u8_scales + 2x2 Mahalanobis GPTQ + down act-order + flip_refine."""
    dev = Wr.device
    E, R, K = Wr.shape
    ng = int(grp.max()) + 1
    gk = grp.to(dev)
    H = Hr.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W = Wr.clone()
    W[dead[:, None, :].expand_as(W)] = 0.0

    # Exact v3 static scales, immediately quantized to u8_scales BEFORE GPTQ!
    s_grp = C.u8_scales(C.group_scales(W, codec, gk, diag.clone(), cb=cb))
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
    cb0, cb1 = cb[:, 0], cb[:, 1]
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
                sc = s_grp[:, :, gk_list[k_pos]]
            else:
                g_id = gk_p[:, k_pos]
                sc = s_grp.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
            inv_sc = torch.where(sc > 0, 1.0 / sc.clamp_min(1e-12), torch.zeros_like(sc))
            t0 = W1[:, :, j:j + 1] * inv_sc[:, :, None]
            t1 = W1[:, :, j + 1:j + 2] * inv_sc[:, :, None]
            u00 = U1[:, j, j][:, None, None]
            u01_r = (U1[:, j, j + 1] / U1[:, j, j])[:, None, None]
            u11 = U1[:, j + 1, j + 1][:, None, None]
            dt0 = t0 - cb0[None, None, :]
            dt1 = t1 - cb1[None, None, :]
            e0 = dt0 / u00
            e1 = (dt1 - dt0 * u01_r) / u11
            idx = (e0 * e0 + e1 * e1).argmin(-1)
            codes_p[:, :, k_pos // 2] = idx
            q2 = cb[idx] * sc[..., None]
            for c in range(2):
                jj = j + c
                e_vec = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                W1[:, :, jj:] -= e_vec[:, :, None] * U1[:, jj, jj:][:, None, :]
                Err[:, :, jj] = e_vec
            j += 2
        W_p[:, :, i2:] -= Err @ U[:, i1:i2, i2:]

    codes = torch.gather(codes_p, 2, inv_perm_p[:, None, :].expand(E, R, K // 2)) if is_down else codes_p
    del U

    # Uniform Hessian-space flip_refine with exact u8_scales refit!
    if flip_passes > 0:
        d_cb = torch.cdist(cb, cb)
        d_cb.fill_diagonal_(float('inf'))
        nn_k = min(4, len(cb) - 1)
        nbr = d_cb.topk(nn_k, largest=False).indices  # [k, 4]
        cb_nbr = cb[nbr]                              # [k, 4, 2]
        gl = gk.tolist()
        T = Wr @ Hr_d
        idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]
        deq = lambda cds, sv: cb[cds].flatten(-2) * sv[..., gk]
        for _ in range(flip_passes):
            Rm = deq(codes, s_grp) @ Hr_d - T
            for j in range(K // 2):
                c0 = 2 * j
                g_id = gl[c0]
                cur = codes[:, :, j]
                sc_j = s_grp[:, :, g_id, None]
                c_cand = cb_nbr[cur]                  # [E, R, 4, 2]
                c_cur_v = cb[cur][:, :, None, :]      # [E, R, 1, 2]
                d0 = (c_cand[..., 0] - c_cur_v[..., 0]) * sc_j
                d1 = (c_cand[..., 1] - c_cur_v[..., 1]) * sc_j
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
            # Refit scales in exact u8_scales grid
            Q_un = cb[codes].flatten(-2)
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

    Q = cb[codes].flatten(-2) * s_grp[..., gk]
    return Q, codes.to(torch.uint8), s_grp.half()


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work-cal4a'))
    p.add_argument('--alloc', default='alloc_v4b_step23r_12p43g')
    p.add_argument('--tag', default='control_A_v3_flip')
    p.add_argument('--flip-passes', type=int, default=2)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--hchunk', type=int, default=32)
    p.add_argument('--prior', type=float, default=256.0)
    a = p.parse_args()

    orig_quant_tensor = BQ.quant_tensor

    def control_A_quant_tensor(W3, codec, rotate, L, H=None, cb=None, damp=0.08,
                               Htq=None, alpha=0.0, qronos_retract_on=False, qronos_alpha=1.0,
                               cholesky_fp64=False, cholesky_fp64_device='cpu'):
        # Intercept ALL rotated MoE experts (pv2/pv25/pv3/nf4b with H != None, even when chunk has 1 expert); trunk uses q6r/q8r
        if codec not in (*C.PV_K, 'nf4b') or not rotate or H is None:
            return orig_quant_tensor(W3, codec, rotate, L, H=H, cb=cb, damp=damp, Htq=Htq, alpha=alpha,
                                     qronos_retract_on=qronos_retract_on, qronos_alpha=qronos_alpha,
                                     cholesky_fp64=cholesky_fp64, cholesky_fp64_device=cholesky_fp64_device)
        E, R, K = W3.shape
        is_down = (K == 512)
        s = C.signs(K, BQ.layer_seed(L, K), W3.device)
        grp = C.xcoal_groups(K, codec)
        out = torch.empty_like(W3)
        packed = {'codes': [], 'scales': []}
        damp_t = torch.as_tensor(damp, device=W3.device, dtype=torch.float32)
        bs = max(1, min(E, 16 if K == 2048 else 32))
        for e0 in range(0, E, bs):
            W = C.rot(W3[e0:e0 + bs].float(), s)
            Hb = C.rot_hessian(H[e0:e0 + bs], s)
            db = damp_t if damp_t.ndim == 0 else damp_t[e0:e0 + bs]
            if codec in C.PV_K:
                Q, codes, sc = quant_v3_pv_batch(W, Hb, codec, grp, cb, db,
                                                 is_down=is_down, flip_passes=a.flip_passes)
            else:
                Q, codes, sc = quant_v3_nf4_batch(W, Hb, grp, db,
                                                  is_down=is_down, flip_passes=a.flip_passes)
            out[e0:e0 + bs] = C.unrot(Q, s).to(W3.dtype)
            packed['codes'].append(codes)
            packed['scales'].append(sc)
        packed = {k: torch.cat(v).cpu() for k, v in packed.items()}
        packed['meta'] = {'codec': codec, 'rotate': rotate, 'seed': BQ.layer_seed(L, K), 'shape': [E, R, K]}
        if cb is not None:
            packed['codebook'] = cb.half().cpu()
        return out, packed

    BQ.quant_tensor = control_A_quant_tensor

    ns = argparse.Namespace(
        src=a.src,
        work=a.work,
        alloc=a.alloc,
        recipe=None,
        tag=a.tag,
        teacher_inputs=False,
        gptaq_alpha=0.0,
        layer_mse=False,
        layers=None,
        bs=a.bs,
        hchunk=a.hchunk,
        prior=a.prior,
        cb='gauss',
        scales='u8',
        skip_eval=False,
        cholesky_fp64=False,
        cholesky_fp64_device='cpu',
        exclude_sinks=False,
        sink_pos=1,
        sink_weight=0.0,
        qronos_retract=False,
        qronos_alpha=1.0,
    )
    t_start = time.time()
    BQ.cmd_gptq(ns)
    BQ.log(f'Control A TOTAL elapsed: {(time.time() - t_start) / 60.0:.2f} min')


if __name__ == '__main__':
    main()
