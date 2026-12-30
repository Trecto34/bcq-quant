#!/usr/bin/env python3
"""Full 40-layer Qwen4-35B-A3B Spinor-BCQ v4 KLD proof (zero edits to ~/bcq-quant or ~/bcq/work-cal4a).

Apples-to-apples comparison vs production BCQ-M (alloc_v4b_step23r_12p43g.json, 12.43 GiB):
  Production BCQ-M baseline (kld.json):
    kld_mean = 0.13870 | non_chat = 0.10116 | top1 = 0.8804 (non_chat 0.8925)
    chat=0.2513 | code=0.1162 | docs=0.0572 | reason=0.0389 | multi=0.1244 | wiki=0.1566

Spinor-BCQ v4 (strictly 0.000 extra bytes inside BCQ's existing u8 scale byte!):
  - 2-bit tight scale grid [0.65, 0.79, 0.90, 1.00] * s_row
  - 64-entry GL(2,R) matrix table:
      M[0]     = 0 (exact dead-group slot)
      M[1]     = 0.48 * I_2 (low-tail scale slot -> 0.312..0.480 * s_row)
      M[2..63] = 62 Joint-EM GL(2,R) Spinor matrices (trained purely on synthetic N(0,1)!)
  - Synthetic Orbit-K-Means Spinor 2D codebooks for pv2, pv25, pv3 (saved once to scratch)
  - Exact 2x2 Mahalanobis Block-GPTQ + down_proj pair act-order + 3-pass all-k flip_refine
  - Exact u8 quantized scales applied BEFORE GPTQ (true packed v4 accuracy, zero optimistic FP16!)
  - Trunk (q8r/q6r), nf4b hot experts, lm_head (q8r), and final_eval 100% identical to prod BCQ-M!
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, '/home/trecto/bcq-quant/code')
sys.path.insert(0, '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch')
import bcq_codecs as C  # noqa: E402
import bcq_quant as BQ  # noqa: E402
import spinor_bcq_ceiling as SC  # noqa: E402
import spinor_bcq_math_breakthrough as MB  # noqa: E402

SCRATCH = '/home/trecto/.gemini/antigravity-cli/brain/443a7cf8-dfea-4ad6-a7bb-68314b8df64e/scratch'
CB_PATH = f'{SCRATCH}/spinor_v4_gl2_64_safe_tables.pt'
OUT_DIR = f'{SCRATCH}/spinor_v4_40L_bcqm'

SC2_GRID = (0.65, 0.79, 0.90, 1.00)
TAIL_MULT = 0.48


def build_or_load_spinor_tables(dev):
    if os.path.exists(CB_PATH):
        d = torch.load(CB_PATH, weights_only=False)
        return {k: (v[0].to(dev), v[1].to(dev)) for k, v in d.items()}

    t0 = time.time()
    # 62 initial GL(2) transforms: 16 angles x 2 refl x {1.0, 1.22} = 64 -> drop 2 redundant or start from 62
    M64_init = MB.make_gl2_64(dev)
    M62_init = M64_init[:62].clone()  # 62 diverse GL(2) seeds
    out = {}
    for codec in ('pv2', 'pv25', 'pv3'):
        k = C.PV_K[codec]
        cb, M62 = MB.train_joint_gl2_orbit(k, M62_init, dev, learn_M=True, n_groups=20000, iters=30, seed=1234)
        # Prepend M[0] = 0 (dead group) and M[1] = 0.48 * I_2 (low-tail group)
        M0 = torch.zeros(1, 2, 2, device=dev, dtype=M62.dtype)
        M1 = (TAIL_MULT * torch.eye(2, device=dev, dtype=M62.dtype))[None]
        M64 = torch.cat([M0, M1, M62], dim=0).half().float()
        out[codec] = (cb.half().float().cpu(), M64.cpu())
        BQ.log(f'Spinor v4 table trained for {codec} (k={k}, A=64 incl. dead+tail)')
    torch.save(out, CB_PATH)
    BQ.log(f'Saved synthetic Spinor v4 tables to {CB_PATH} in {time.time() - t0:.1f}s')
    return {k: (v[0].to(dev), v[1].to(dev)) for k, v in out.items()}


def quant_scale_2s_safe(s, ai):
    """Exact 2-bit tight scale [0.65, 0.79, 0.90, 1.00] * s_row, aware of M[0]=0 and M[1]=0.48*I."""
    s = s.float()
    smax = s.amax(-1, keepdim=True).half()  # [E, R, 1]
    den = torch.where(smax > 0, smax, torch.ones_like(smax)).float()
    t = (s / den).clamp(0.0, 1.0)
    # If ai == 1 (tail slot), M[1] already carries 0.48x, so divide t by 0.48 before snapping to [0.65..1.00]!
    t_eff = torch.where(ai == 1, (t / TAIL_MULT).clamp(0.0, 1.0), t)
    grid = torch.tensor(SC2_GRID, device=s.device, dtype=torch.float16).float()
    mid = 0.5 * (grid[1:] + grid[:-1])
    q_sc = grid[torch.bucketize(t_eff.contiguous(), mid)] * smax.float()
    # Dead groups (ai == 0 or smax == 0) get exact 0
    q_sc = torch.where((ai == 0) | (smax <= 0), torch.zeros_like(q_sc), q_sc)
    return q_sc


def quant_spinor_v4_batch(Wr, Hr, codec, grp, cb, M64, damp, is_down=False, flip_passes=3):
    """Fast vectorized Spinor-BCQ v4 quantizer for one expert batch [E, R, K] (already WHT-32 rotated)."""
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

    # Precompute transformed codebooks for M[2..63] ([62, k, 2]) and M[0..63] ([64, k, 2])
    cb_all = torch.einsum('aij,kj->aki', M64, cb)  # [64, k, 2]
    cb_main = cb_all[2:]                           # [62, k, 2]

    # Step 1: Initial RMS scales & tail/dead detection
    v = W[:, :, order].reshape(E, R, ng, gs // 2, 2)
    a = diag[:, order].reshape(E, 1, ng, gs // 2, 2)
    s_init = ((a * v * v).sum((-2, -1), keepdim=True) / a.sum((-2, -1), keepdim=True).clamp_min(1e-30)).sqrt()
    smax = s_init.amax(dim=2, keepdim=True)  # [E, R, 1, 1, 1]
    rel = s_init / smax.clamp_min(1e-12)     # [E, R, ng, 1, 1]
    is_dead_g = (s_init[..., 0, 0] <= 1e-9) | (smax[..., 0, 0] <= 1e-9)
    is_tail_g = (~is_dead_g) & (rel[..., 0, 0] < 0.56)

    u = v / s_init.clamp_min(1e-10)          # [E, R, ng, 64, 2]
    u_flat = u.reshape(-1, 2)
    a_pair = a.mean(-1)                      # [E, 1, ng, 64]

    # Pick best M_a in 2..63 via ONE batched GEMM per expert-slice (peak temp < 128 MB, zero 8 GB e_all!)
    k_cb = cb.shape[0]
    cb_m_flat = cb_main.reshape(62 * k_cb, 2)               # [62*k, 2]
    cb_m_n2 = cb_m_flat.pow(2).sum(-1)                      # [62*k]
    cb_m_T = (-2.0 * cb_m_flat).T.contiguous()              # [2, 62*k]
    best_ai = torch.empty((E, R, ng), dtype=torch.long, device=dev)
    # Process row-chunks so [rows * ng * 64, 62 * k] stays <= ~128 MB
    pairs_per_row = ng * (gs // 2)
    max_pairs = max(pairs_per_row, int(32_000_000 // (62 * k_cb)))
    r_step = max(1, min(R, max_pairs // pairs_per_row))
    for e in range(E):
        ae = a_pair[e, 0]                                   # [ng, 64]
        for r0 in range(0, R, r_step):
            r1 = min(R, r0 + r_step)
            uc = u[e, r0:r1].reshape(-1, 2)                 # [C, 2]
            un2 = uc.pow(2).sum(-1, keepdim=True)
            d2 = (uc @ cb_m_T + cb_m_n2[None, :] + un2).view(r1 - r0, ng, gs // 2, 62, k_cb)
            e_p = d2.amin(dim=-1)                           # [dr, ng, 64, 62]
            best_ai[e, r0:r1] = (e_p * ae[None, :, :, None]).sum(dim=2).argmin(dim=-1) + 2
            del uc, un2, d2, e_p

    best_ai = torch.where(is_tail_g, torch.ones_like(best_ai), best_ai)
    best_ai = torch.where(is_dead_g, torch.zeros_like(best_ai), best_ai)

    # 1-iter matmul LS scale refine (before snapping to 4 coarse 2-bit levels!) -> zero 536MB broadcast!
    s_grp = s_init[..., 0, 0].clamp_min(1e-10).clone()
    cb_all_n2 = cb_all.pow(2).sum(-1)  # [64, k]
    for e in range(E):
        pe, ae, se, aie = v[e], a[e, 0], s_grp[e], best_ai[e]
        c_e = cb_all[aie]                                   # [R, ng, k, 2]
        cn2 = cb_all_n2[aie]                                # [R, ng, k]
        te = pe / se[..., None, None]                       # [R, ng, 64, 2]
        # dist2 = ||te||^2 + ||c||^2 - 2 te @ c^T (drop ||te||^2 since constant for argmin!)
        idx = (cn2[:, :, None, :] - 2.0 * torch.matmul(te, c_e.transpose(-1, -2))).argmin(-1)  # [R, ng, 64]
        qe = c_e.gather(2, idx[..., None].expand(R, ng, gs // 2, 2))
        num = (ae * pe * qe).sum((-2, -1))
        den = (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
        s_grp[e] = torch.where(aie > 0, (num / den).clamp_min(1e-10), torch.zeros_like(se))
    # Note: for ai==1, LS already solved pe ~ se * (0.48 * cb) -> se is already in [0.65..1.00]*smax!
    # So quant_scale_2s_safe snaps se directly against smax (no extra /0.48 needed since cb_all[1] has 0.48!)
    smax_f = s_grp.amax(-1, keepdim=True).half()
    den_f = torch.where(smax_f > 0, smax_f, torch.ones_like(smax_f)).float()
    t_s = (s_grp / den_f).clamp(0.0, 1.0)
    grid = torch.tensor(SC2_GRID, device=dev, dtype=torch.float16).float()
    mid = 0.5 * (grid[1:] + grid[:-1])
    s_grp = grid[torch.bucketize(t_s.contiguous(), mid)] * smax_f.float()
    s_grp = torch.where((best_ai == 0) | (smax_f <= 0), torch.zeros_like(s_grp), s_grp)

    # Step 2: Exact 2x2 Mahalanobis Block-GPTQ (+ pair act-order on down_proj only!)
    lam = damp * diag.mean(-1)
    Hr_d = H + torch.diag_embed(lam[:, None].expand(E, K))

    if is_down:
        pair_energy = diag.reshape(E, K // 2, 2).sum(-1)
        perm_p = torch.argsort(pair_energy, dim=-1, descending=True)
        inv_perm_p = torch.argsort(perm_p, dim=-1)
        perm_k = torch.stack([2 * perm_p, 2 * perm_p + 1], dim=-1).reshape(E, K)
        W_p = torch.gather(W, 2, perm_k[:, None, :].expand(E, R, K))
        H_p = torch.gather(H, 1, perm_k[:, :, None].expand(E, K, K))
        H_p = torch.gather(H_p, 2, perm_k[:, None, :].expand(E, K, K))
        gk_p = gk[perm_k]
        U = C.cholesky_upper_inv(H_p, lam)
        del H, H_p
    else:
        W_p = W
        gk_p = gk[None, :].expand(E, K)
        U = C.cholesky_upper_inv(H, lam)
        del H

    codes_p = torch.zeros(E, R, K // 2, dtype=torch.long, device=dev)
    # Cache cb_all[best_ai[:, :, g]] when not act-ordered (16 gathers instead of 1024 -> eliminates 128 GB churn!)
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
                sc = s_grp[:, :, g_id]                      # [E, R]
                c_cur = cb_cache.get(g_id)
                if c_cur is None:
                    c_cur = cb_all[best_ai[:, :, g_id]]     # [E, R, k, 2]
                    cb_cache[g_id] = c_cur
            else:
                g_id = gk_p[:, k_pos]
                sc = s_grp.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
                ai_cur = best_ai.gather(2, g_id[:, None, None].expand(E, R, 1))[:, :, 0]
                c_cur = cb_all[ai_cur]

            # Exact 2x2 Mahalanobis OBQ in normalized space t = w2 / sc (avoids allocating q_cand = c_cur * sc!)
            inv_sc = torch.where(sc > 0, 1.0 / sc.clamp_min(1e-12), torch.zeros_like(sc))
            t0 = W1[:, :, j:j + 1] * inv_sc[:, :, None]     # [E, R, 1]
            t1 = W1[:, :, j + 1:j + 2] * inv_sc[:, :, None]
            u00 = U1[:, j, j][:, None, None]
            u01_r = (U1[:, j, j + 1] / U1[:, j, j])[:, None, None]
            u11 = U1[:, j + 1, j + 1][:, None, None]
            dt0 = t0 - c_cur[..., 0]                        # [E, R, k]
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
    del U

    g_pair = gk[0::2]
    def deq_all(cds, sv, aiv):
        return (cb_all[aiv[:, :, g_pair], cds] * sv[:, :, g_pair, None]).flatten(-2)

    # Step 3: Fast group-hoisted top-4 neighbor flip_refine (zero inner cb_all fancy-index!) + exact 2-bit scale refit
    if flip_passes > 0:
        d_cb = torch.cdist(cb, cb)
        d_cb.fill_diagonal_(float('inf'))
        nn_k = min(4, k_cb - 1)
        nbr = d_cb.topk(nn_k, largest=False).indices  # [k, 4]
        T = Wr @ Hr_d
        idx_g = [(gk == g).nonzero()[:, 0] for g in range(ng)]
        pair_g = [ig[0::2] // 2 for ig in idx_g]      # list of [64] pair indices per group
        # Pre-gather neighbor centroids for every (ai, k) -> cb_nbr [64, k, 4, 2] (only 128 KB!)
        cb_nbr = cb_all[:, nbr]                       # [64, k, 4, 2]
        for _ in range(flip_passes):
            Rm = deq_all(codes, s_grp, best_ai) @ Hr_d - T
            for g in range(ng):
                ai_g = best_ai[:, :, g]               # [E, R]
                sc_g = s_grp[:, :, g, None]           # [E, R, 1]
                # Hoist group centroid table ONCE per 64 pairs!
                cg_cur_tab = cb_all[ai_g]             # [E, R, k, 2]
                cg_nbr_tab = cb_nbr[ai_g]             # [E, R, k, 4, 2]
                for j in pair_g[g].tolist():
                    c0 = 2 * j
                    cur = codes[:, :, j]              # [E, R]
                    c_cur_v = cg_cur_tab.gather(2, cur[:, :, None, None].expand(E, R, 1, 2))  # [E, R, 1, 2]
                    c_cand = cg_nbr_tab.gather(2, cur[:, :, None, None, None].expand(E, R, 1, nn_k, 2))[:, :, 0]  # [E, R, 4, 2]
                    d0 = (c_cand[..., 0] - c_cur_v[..., 0]) * sc_g
                    d1 = (c_cand[..., 1] - c_cur_v[..., 1]) * sc_g
                    r0 = Rm[:, :, c0:c0 + 1]
                    r1 = Rm[:, :, c0 + 1:c0 + 2]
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
                        cand = nbr[cur]
                        codes[:, :, j] = torch.where(acc, cand.gather(2, bi_u)[..., 0], cur)
            # Refit scales in exact 2-bit tight grid
            Q_un = cb_all[best_ai[:, :, g_pair], codes].flatten(-2)
            A_m = Q_un.new_zeros(E, R, ng, ng)
            c_v = Q_un.new_zeros(E, R, ng)
            for g, ig in enumerate(idx_g):
                Pm = Q_un[..., ig] @ Hr_d[:, ig, :]
                for g2, ig2 in enumerate(idx_g):
                    A_m[..., g, g2] = (Pm[..., ig2] * Q_un[..., ig2]).sum(-1)
                c_v[..., g] = (Q_un[..., ig] * T[..., ig]).sum(-1)
            A_m = 0.5 * (A_m + A_m.transpose(-1, -2))
            s_ls = torch.linalg.solve_ex(A_m, c_v[..., None])[0][..., 0].clamp_min(1e-10)
            smax_n = s_ls.amax(-1, keepdim=True).half()
            den_n = torch.where(smax_n > 0, smax_n, torch.ones_like(smax_n)).float()
            t_n = (s_ls / den_n).clamp(0.0, 1.0)
            s_new = grid[torch.bucketize(t_n.contiguous(), mid)] * smax_n.float()
            s_new = torch.where((best_ai == 0) | (smax_n <= 0), torch.zeros_like(s_new), s_new)
            en = lambda sv: (sv[..., None, :] @ A_m @ sv[..., :, None])[..., 0, 0] - 2 * (sv * c_v).sum(-1)
            ok = torch.isfinite(s_new).all(-1) & (s_new >= 0).all(-1) & (en(s_new) < en(s_grp))
            s_grp = torch.where(ok[..., None], s_new, s_grp)

    Q = deq_all(codes, s_grp, best_ai)
    return Q, codes.to(torch.uint8), s_grp.half(), best_ai.to(torch.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work-cal4a'))
    p.add_argument('--alloc', default='alloc_v4b_step23r_12p43g')
    p.add_argument('--layers', default='0:40')
    p.add_argument('--flip-passes', type=int, default=1)
    p.add_argument('--flip-passes-down', type=int, default=2)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--hchunk', type=int, default=32)
    p.add_argument('--prior', type=float, default=256.0)
    a = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    dev = 'cuda'
    spinor_tables = build_or_load_spinor_tables(dev)

    # Monkey-patch bcq_quant.quant_tensor ONLY for rotated pv2/pv25/pv3 experts!
    orig_quant_tensor = BQ.quant_tensor

    def spinor_quant_tensor(W3, codec, rotate, L, H=None, cb=None, damp=0.08,
                            Htq=None, alpha=0.0, qronos_retract_on=False, qronos_alpha=1.0,
                            cholesky_fp64=False, cholesky_fp64_device='cpu'):
        if codec not in C.PV_K or not rotate or H is None:
            return orig_quant_tensor(W3, codec, rotate, L, H=H, cb=cb, damp=damp, Htq=Htq, alpha=alpha,
                                     qronos_retract_on=qronos_retract_on, qronos_alpha=qronos_alpha,
                                     cholesky_fp64=cholesky_fp64, cholesky_fp64_device=cholesky_fp64_device)
        E, R, K = W3.shape
        is_down = (K == 512)  # Qwen4-35B-A3B: gate_up K=2048, down K=512
        s = C.signs(K, BQ.layer_seed(L, K), W3.device)
        grp = C.xcoal_groups(K, codec)
        cb_sp, M64_sp = spinor_tables[codec]
        out = torch.empty_like(W3)
        damp_t = torch.as_tensor(damp, device=W3.device, dtype=torch.float32)
        # Keep batch size VRAM-safe on 10 GB RTX 3080 alongside mlp_cache + chunk Hessians
        bs = max(1, min(E, 16 if K == 2048 else 32))
        for e0 in range(0, E, bs):
            W = C.rot(W3[e0:e0 + bs].float(), s)
            Hb = C.rot_hessian(H[e0:e0 + bs], s)
            db = damp_t if damp_t.ndim == 0 else damp_t[e0:e0 + bs]
            fp_use = a.flip_passes_down if is_down else a.flip_passes
            Q, _, _, _ = quant_spinor_v4_batch(W, Hb, codec, grp, cb_sp, M64_sp, db,
                                               is_down=is_down, flip_passes=fp_use)
            out[e0:e0 + bs] = C.unrot(Q, s).to(W3.dtype)
        # Return lightweight dummy packed dict (we don't save 20 GB of layer*.pt during KLD proof!)
        return out, {'scales': torch.zeros(1), 'meta': {'codec': codec, 'spinor_v4': True}}

    BQ.quant_tensor = spinor_quant_tensor

    # Also patch Bg.save so we skip writing 20 GB layer*.pt blobs (only save streams.pt checkpoint!)
    orig_bg_save = BQ.Bg.save
    def lean_bg_save(self, path, obj=None, stream_fn=None):
        if stream_fn is not None:
            return orig_bg_save(self, path, obj=obj, stream_fn=stream_fn)
        return None
    BQ.Bg.save = lean_bg_save

    # Run exact cmd_gptq on scratch workdir symlinking corpus/ref/alloc so ~/bcq/work-cal4a is untouched!
    run_work = f'{OUT_DIR}/work'
    os.makedirs(run_work, exist_ok=True)
    for fn in ('corpus.pt', 'ref_top64.pt', f'{a.alloc}.json'):
        dst = f'{run_work}/{fn}'
        if not os.path.exists(dst):
            os.symlink(f'{a.work}/{fn}', dst)

    ns = argparse.Namespace(
        src=a.src,
        work=run_work,
        alloc=a.alloc,
        recipe=None,
        tag='spinor_v4',
        teacher_inputs=False,
        gptaq_alpha=0.0,
        layer_mse=False,
        layers=a.layers,
        bs=a.bs,
        hchunk=a.hchunk,
        prior=a.prior,
        cb='gauss',
        scales='fp16',  # scales already quantized to exact 2-bit Spinor u8 inside spinor_quant_tensor!
        skip_eval=(a.layers != '0:40'),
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
    BQ.log(f'TOTAL elapsed: {(time.time() - t_start) / 60.0:.2f} min')


if __name__ == '__main__':
    main()
