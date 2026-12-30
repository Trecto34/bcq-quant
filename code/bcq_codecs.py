"""BCQ codecs, rotation, scale groups and GPTQ (torch; runs on the pc).

Codecs (bits per weight incl. f16 scales):
  q8r   8.125  int8 symmetric, g128 RTN (router, head, HC, attn, shared_expert, small/sensitive tensors)
  q6r   6.125  int6 symmetric (-31..31), g128 GPTQ (sensitive trunk: GDN)
  nf4b  4.125  NF4 levels x group scale (hot experts, fallback trunk)
  pv3   3.125  2D pair-VQ, 64 entries (v4 candidate: fills the pv25 -> nf4b gap)
  pv25  2.625  2D pair-VQ, 32 entries (warm experts)
  pv2   2.125  2D pair-VQ, 16 entries (cold experts)
Pairs are adjacent k (2i, 2i+1), as the GEMV shader reads them (f16vec2 of x).
Scale groups follow the XCOAL load order of tests/bcq_bench/bcq_gemv.comp: load li = t*LPR + j covers
x groups (t*XPL+e)*LPR + j (8 k each), and scale group = li*WPL/128. GPTQ uses static groups, so a
group's k set may be strided.
"""
import math
import torch

BITS = {'q8r': 8.125, 'q6r': 6.125, 'nf4b': 4.125, 'pv3': 3.125, 'pv25': 2.625, 'pv2': 2.125}
PV_K = {'pv2': 16, 'pv25': 32, 'pv3': 64}   # pair-VQ codebook entries
def scale_bpw(K, mode='fp16'):
    """Scale-metadata cost in bits per weight. fp16 stores one 2-byte scale per 128 weights; the V5-2A u8 format
    stores one fp16 super-scale per row plus one u8 per group (scale_g = q_g * s_row)."""
    if mode == 'fp16':
        return 16.0 / G
    if mode == 'u8':
        return (8.0 * (K // G) + 16.0) / K
    raise ValueError(mode)


def bits_of(codec, K, mode='fp16'):
    """Total bits per weight of a codec under a scale format; BITS assumes the fp16 layout."""
    return BITS[codec] - scale_bpw(K, 'fp16') + scale_bpw(K, mode)


def u8_scales(s):
    """Quantize group scales [E,R,ng] onto the u8 grid exactly as the u8 format decodes them: one fp16 super-scale
    per row, one u8 per group, scale_g = clamp(round(s_g / s_row), 1, 255) * s_row. Returns fp32 [E,R,ng].

    Rows whose scales underflow fp16 store s_row == 0, so every group of that row decodes to 0; the divide must
    then be against 1.0, not against the zero super-scale, or dead rows (all-zero experts, pruned rows) produce
    inf/NaN and the first token that routes there NaNs the whole eval stream."""
    s = s.float()
    smax = s.amax(-1, keepdim=True)
    srow = (smax / 255.0).half()
    den = torch.where(srow > 0, srow, torch.ones_like(srow)).float()
    q = torch.clamp(torch.round(s / den), 1.0, 255.0)
    return q * srow.float()


NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]).half().float()
G = 128


def wpl(codec):
    return 32 if codec in ('nf4b', 'q6r', 'q8r') else 64


def xcoal_groups(K, codec):
    """group id (0..K/128-1) for every k under the XCOAL layout (LPR = gcd(32, K/WPL))."""
    W = wpl(codec)
    if codec == 'q8r' or K % W:
        return torch.arange(K) // G
    LPR = math.gcd(32, K // W)
    if K % (LPR * W):
        return torch.arange(K) // G
    T = K // (LPR * W)
    XPL = W // 8
    g = torch.empty(K, dtype=torch.long)
    for t in range(T):
        for j in range(LPR):
            li = t * LPR + j
            for e in range(XPL):
                xg = (t * XPL + e) * LPR + j
                g[xg * 8:(xg + 1) * 8] = li * W // G
    return g


# ---------------- rotation: random-sign Walsh-Hadamard, block 32 along K ----------------

def _h32(dev):
    H = torch.ones(1, 1)
    while H.shape[0] < 32:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(32)).to(dev)


def signs(K, seed, dev):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (K,), generator=g) * 2 - 1).float().to(dev)


def rot(W, s):
    """W' = (W * s) @ blockdiag(H32): rotate the input (last) dim. W [..., K] float."""
    K = W.shape[-1]
    H = _h32(W.device)
    return ((W * s).reshape(*W.shape[:-1], K // 32, 32) @ H).reshape(W.shape)


def unrot(Wr, s):
    K = Wr.shape[-1]
    H = _h32(Wr.device)
    return (Wr.reshape(*Wr.shape[:-1], K // 32, 32) @ H).reshape(Wr.shape) * s


def rot_hessian(H, s):
    """H' = R^T H R for x' = x R, R = diag(s) blockdiag(H32). H [..., K, K]."""
    return rot(rot(H, s).transpose(-1, -2), s).transpose(-1, -2)


# ---------------- codebooks ----------------

def kmeans2d(p, k, iters=30, seed=0, w=None):
    g = torch.Generator(device='cpu').manual_seed(seed)
    c = p[torch.randperm(len(p), generator=g)[:k].to(p.device)].clone()
    w = torch.ones(len(p), device=p.device) if w is None else w
    for _ in range(iters):
        idx = torch.cdist(p, c).argmin(1)
        num = torch.zeros_like(c).index_add_(0, idx, p * w[:, None])
        den = torch.zeros(k, device=p.device).index_add_(0, idx, w)
        c = torch.where(den[:, None] > 0, num / den.clamp_min(1e-30)[:, None], c)
    return c


_GAUSS = {}


def gauss_codebook(k, dev):
    """Fixed codebook for rotated weights: k-means on N(0,1) pairs (rotated weights are Gaussian, P0.3)."""
    if k not in _GAUSS:
        g = torch.Generator().manual_seed(1234)
        _GAUSS[k] = kmeans2d(torch.randn(400_000, 2, generator=g), k, iters=60)
    return _GAUSS[k].half().float().to(dev)


def fit_codebook(W, k, dev, grp=None):
    """Per-tensor codebook (unrotated down): k-means on rms-normalized pairs of W [..., K]."""
    if grp is not None:
        order = torch.argsort(grp.to(W.device), stable=True)
        W = W[..., order]
    v = W.reshape(-1, G)
    if len(v) > 8192:   # 8192 groups = 524K pairs
        v = v[torch.randperm(len(v), device=v.device)[:8192]]
    v = v.float()
    v = v / v.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    return kmeans2d(v.reshape(-1, 2).to(dev), k).half().float()


# ---------------- static group scales ----------------

def group_scales(W, codec, grp, d, cb=None):
    """W [E, R, K] (rotated basis), grp [K] group ids, d [E, K] Hessian diagonal.
    Returns scales [E, R, ngroups] (f16-rounded)."""
    E, R, K = W.shape
    ng = int(grp.max()) + 1
    order = torch.argsort(grp, stable=True)
    v = W[:, :, order].reshape(E, R, ng, -1)                 # [E,R,ng,gs]
    a = d[:, order].reshape(E, 1, ng, -1)
    if codec == 'q8r':
        s = v.abs().amax(-1) / 127
    elif codec == 'q6r':
        amax = v.abs().amax(-1).clamp_min(1e-12) / 31.0
        best = torch.full_like(amax, float('inf'))
        s = amax.clone()
        for f in torch.linspace(0.75, 1.05, 13).tolist():
            sc = amax * f
            q = torch.clamp(torch.round(v / sc[..., None]), -31, 31) * sc[..., None]
            e = (a * (v - q) ** 2).sum(-1)
            m = e < best
            best = torch.where(m, e, best)
            s = torch.where(m, sc, s)
    elif codec == 'nf4b':
        lv = NF4.to(W.device)
        amax = v.abs().amax(-1).clamp_min(1e-12)
        best = torch.full_like(amax, float('inf'))
        s = amax.clone()
        for f in torch.linspace(0.55, 1.1, 23).tolist():
            sc = amax * f
            q = nearest_levels(v / sc[..., None], lv) * sc[..., None]
            e = (a * (v - q) ** 2).sum(-1)
            m = e < best
            best = torch.where(m, e, best)
            s = torch.where(m, sc, s)
    else:  # pv: weighted rms init + 3-iter weighted LS scale refine (matches P0.3 q_pv)
        s = ((a * v * v).sum(-1) / a.sum(-1).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
        if cb is not None:
            gs = v.shape[-1]
            s_out = torch.empty_like(s)
            for e in range(E):
                pe = v[e].reshape(R, ng, gs // 2, 2)
                ae = a[e, 0].reshape(1, ng, gs // 2, 2)
                se = s[e]
                for _ in range(3):
                    te = (pe / se[..., None, None]).reshape(-1, 2)
                    idx = torch.cdist(te, cb).argmin(-1).reshape(R, ng, gs // 2)
                    qe = cb[idx]
                    se = (ae * pe * qe).sum((-2, -1)) / (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
                    se = se.clamp_min(1e-10)
                s_out[e] = se
            s = s_out
    return s.clamp_min(1e-10).half().float()


def nearest_levels(t, lv):
    mid = (lv[1:] + lv[:-1]) / 2
    return lv[torch.bucketize(t.contiguous(), mid)]


# ---------------- quantizers for one column / one pair ----------------

def q_col(w, s, codec):
    """w [E,R], s [E,R] -> dequantized column."""
    if codec == 'q8r':
        return torch.clamp(torch.round(w / s), -127, 127) * s
    if codec == 'q6r':
        return torch.clamp(torch.round(w / s), -31, 31) * s
    return nearest_levels(w / s, NF4.to(w.device)) * s


def q_pair(w2, s, cb):
    """w2 [E,R,2], s [E,R], cb [k,2] -> (dequantized [E,R,2], idx [E,R])."""
    t = w2 / s[..., None]
    d = (t[..., None, :] - cb).pow(2).sum(-1)               # [E,R,k]
    idx = d.argmin(-1)
    return cb[idx] * s[..., None], idx


# ---------------- GPTQ ----------------

def cholesky_upper_inv(H, lam, fp64=False, fp64_device='cpu'):
    """Compute the upper-triangular Cholesky factor U of (H + diag(lam))^{-1}, i.e. U^T U = (H + diag(lam))^{-1}.

    When fp64=False (default), preserves the exact FP32 3-pass behavior (cholesky_ex -> cholesky_inverse ->
    upper cholesky) on H.device so existing pipelines are unchanged.

    When fp64=True, promotes H and lam to float64 on fp64_device ('cpu' default for 1/64-FP64 consumer GPUs
    such as RTX 3080, or 'gpu'/'cuda'), symmetrizes 0.5 * (H + H^T), adds diagonal damping in FP64, and uses
    single-pass exact FP64 reverse Cholesky + triangular solve:
        Hrev = J H J,  Lrev Lrev^T = Hrev,  U = J Lrev^{-1} J
    where J flips both matrix dimensions. Because J is an orthogonal involution, U is upper triangular with
    positive diagonal and satisfies U^T U = H^{-1} without forming H^{-1} explicitly. Adaptive damping escalates
    only on still-failing experts (exact 10x, 100x, 1000x total lam). Casts U back to H.dtype on H.device.
    """
    assert H.ndim == 3 and H.shape[-1] == H.shape[-2], f'cholesky_upper_inv: expected [E,K,K], got {tuple(H.shape)}'
    E, K, _ = H.shape
    out_dev, out_dtype = H.device, H.dtype
    if not fp64:
        H = H.clone()
        H += torch.diag_embed(lam[:, None].expand(E, K))
        # A cold or rank-deficient expert can stay non-PD at its adaptive damping (real failure: layer 13 of the
        # v4a-cal4a u8 alloc, leading minor 1089). Escalate damping only on the offending batch elements, up to
        # 1000x, and symmetrize first; the heavy damping only softens GPTQ for that expert, it never corrupts others.
        # a corrupted H (NaN/Inf) must fail loudly, not be 'fixed' by damping escalation
        assert torch.isfinite(H).all(), f'gptq: non-finite H for experts {(~torch.isfinite(H)).flatten(1).any(1).nonzero().flatten().tolist()}'
        L, info = torch.linalg.cholesky_ex(H)
        if info.any():
            bad = info != 0
            for it in range(3):
                Hb = 0.5 * (H[bad] + H[bad].transpose(-1, -2))
                H[bad] = Hb + torch.diag_embed((lam[bad] * 10.0 ** (it + 1))[:, None].expand(int(bad.sum()), K))
                L, info = torch.linalg.cholesky_ex(H)
                if not info.any():
                    break
            print(f'gptq: escalated damping on {int(bad.sum())} non-PD expert(s), info={info.tolist()}')
            assert not info.any(), f'gptq: H still not positive-definite after 1000x damping: {info.nonzero().flatten().tolist()}'
        Hinv = torch.cholesky_inverse(L)
        U, info = torch.linalg.cholesky_ex(Hinv, upper=True)
        if info.any():
            # The FP32 inverse of a PD but ill-conditioned H can lose positive-definiteness: redo only those experts
            # in FP64. H already carries lam (and any escalation), so no extra damping is added here.
            bad = info != 0
            print(f'gptq: FP64 redo for {int(bad.sum())} expert(s) with a non-PD FP32 inverse, info={info.tolist()}')
            U[bad] = cholesky_upper_inv(H[bad], torch.zeros_like(lam[bad]), fp64=True, fp64_device=fp64_device)
        return U

    mode = str(fp64_device).lower()
    if mode == 'cpu':
        calc_dev = torch.device('cpu')
    elif mode in ('gpu', 'cuda'):
        calc_dev = out_dev if out_dev.type == 'cuda' else torch.device('cuda')
    else:
        raise ValueError(f'cholesky_upper_inv: unknown fp64_device={fp64_device!r} (expected "cpu" or "gpu")')

    # Transfer in input dtype (halves PCIe D2H bandwidth for FP32 -> CPU), then promote to FP64.
    H_in = H.detach().to(calc_dev)
    H64 = H_in.to(torch.float64)
    if H64 is H_in:
        H64 = H64.clone()
    del H_in
    lam64 = lam.detach().to(calc_dev, dtype=torch.float64)

    # Corrupted H or damping (NaN/Inf) must fail loudly, not be masked by damping escalation.
    assert torch.isfinite(H64).all(), f'gptq: non-finite H for experts {(~torch.isfinite(H64)).flatten(1).any(1).nonzero().flatten().tolist()}'
    assert torch.isfinite(lam64).all(), f'gptq: non-finite damping for experts {(~torch.isfinite(lam64)).nonzero().flatten().tolist()}'

    H64 = 0.5 * (H64 + H64.transpose(-1, -2))
    Hrev = H64.flip(-2, -1)
    del H64
    Hrev.diagonal(dim1=-2, dim2=-1).add_(lam64[:, None])
    Lrev, info = torch.linalg.cholesky_ex(Hrev)
    if info.any():
        bad_orig = info != 0
        still_bad = bad_orig.clone()
        added = torch.ones(E, dtype=torch.float64, device=calc_dev)  # 1x lam64 already added
        for mult in (10.0, 100.0, 1000.0):
            idx = still_bad.nonzero().flatten()
            delta = (mult - added[idx]) * lam64[idx]
            Hb = Hrev[idx]
            Hb.diagonal(dim1=-2, dim2=-1).add_(delta[:, None])
            Hrev[idx] = Hb
            added[idx] = mult
            Lb, info_b = torch.linalg.cholesky_ex(Hb)
            Lrev[idx] = Lb
            info[idx] = info_b
            still_bad[idx] = info_b != 0
            if not still_bad.any():
                break
        print(f'gptq: escalated damping on {int(bad_orig.sum())} non-PD expert(s), info={info.tolist()}')
        assert not info.any(), f'gptq: H still not positive-definite after 1000x damping: {info.nonzero().flatten().tolist()}'
    del Hrev

    # Solve Lrev @ Urev = I in exact FP64, cast before flipping to halve memory bandwidth.
    eye = torch.eye(K, dtype=torch.float64, device=calc_dev).expand(E, K, K)
    Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
    del Lrev
    U = Urev.to(out_dtype).flip(-2, -1).contiguous()
    del Urev
    return U.to(out_dev)


def gptq(W, H, codec, grp, cb=None, damp=0.08, block=128, cholesky_fp64=False, cholesky_fp64_device='cpu'):
    """Batched GPTQ. W [E,R,K] float32 (basis already rotated), H [E,K,K] float32.
    damp: float or [E] tensor of per-expert damping fractions.
    cholesky_fp64: if True, run exact FP64 Cholesky inversion via cholesky_upper_inv (default False).
    cholesky_fp64_device: 'cpu' (default, CPU BLAS) or 'gpu' when cholesky_fp64=True.
    Returns (What [E,R,K], codes [E,R,K or K/2] uint8, scales [E,R,ng] f16)."""
    E, R, K = W.shape
    W = W.clone()
    H = H.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W[dead[:, None, :].expand_as(W)] = 0
    s = group_scales(W, codec, grp.to(W.device), diag.clone(), cb=cb)
    if cholesky_fp64:
        d_t = torch.as_tensor(damp, device=W.device, dtype=torch.float64)
        lam = d_t * diag.double().mean(-1)
    else:
        d_t = torch.as_tensor(damp, device=W.device, dtype=W.dtype)
        lam = d_t * diag.mean(-1)
    U = cholesky_upper_inv(H, lam, fp64=cholesky_fp64, fp64_device=cholesky_fp64_device)
    del H
    gk = grp.to(W.device)
    pair = codec in PV_K
    Q = torch.zeros_like(W)
    codes = torch.zeros(E, R, K // 2 if pair else K, dtype=torch.uint8, device=W.device)
    nf4_mid = (NF4.to(W.device)[1:] + NF4.to(W.device)[:-1]) / 2 if codec == 'nf4b' else None
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k = i1 + j
            sc = s[:, :, gk[k]]
            if pair:
                q2, idx = q_pair(W1[:, :, j:j + 2], sc, cb)
                codes[:, :, k // 2] = idx.to(torch.uint8)
                for c in range(2):
                    jj = j + c
                    e = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                    W1[:, :, jj:] -= e[:, :, None] * U1[:, jj, jj:][:, None, :]
                    Q[:, :, i1 + jj] = q2[:, :, c]
                    Err[:, :, jj] = e
                j += 2
            else:
                q = q_col(W1[:, :, j], sc, codec)
                if codec == 'q8r':
                    codes[:, :, k] = (torch.round(q / sc) + 128).clamp(0, 255).to(torch.uint8)
                elif codec == 'q6r':
                    codes[:, :, k] = (torch.round(q / sc) + 32).clamp(1, 63).to(torch.uint8)
                else:
                    codes[:, :, k] = torch.bucketize((q / sc).contiguous(), nf4_mid).to(torch.uint8)
                e = (W1[:, :, j] - q) / U1[:, j, j][:, None]
                W1[:, :, j:] -= e[:, :, None] * U1[:, j, j:][:, None, :]
                Q[:, :, k] = q
                Err[:, :, j] = e
                j += 1
        W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    return Q, codes, s.half()


def rtn(W, codec, grp, cb=None):
    """Round-to-nearest with the same static scales (no Hessian): for small tensors and P2 scans."""
    E, R, K = W.shape
    d = torch.ones(E, K, device=W.device)
    s = group_scales(W, codec, grp.to(W.device), d, cb=cb)
    sk = s[:, :, grp.to(W.device)]                          # [E,R,K]
    if codec in PV_K:
        t = (W / sk).reshape(E, R, K // 2, 2)
        idx = torch.stack([torch.cdist(t[e].reshape(-1, 2), cb).argmin(1) for e in range(E)]).reshape(E, R, K // 2)
        Q = cb[idx].reshape(E, R, K) * sk
        return Q, idx.to(torch.uint8), s.half()
    if codec == 'q8r':
        c = torch.clamp(torch.round(W / sk), -127, 127)
        return c * sk, (c + 128).to(torch.uint8), s.half()
    if codec == 'q6r':
        c = torch.clamp(torch.round(W / sk), -31, 31)
        return c * sk, (c + 32).to(torch.uint8), s.half()
    lv = NF4.to(W.device)
    c = torch.bucketize((W / sk).contiguous(), (lv[1:] + lv[:-1]) / 2)
    return lv[c] * sk, c.to(torch.uint8), s.half()


# ---------------- P5b: Hessian-space pair-flip refinement (unfrozen pair-VQ codes) ----------------

def pv_energy(Wh, Hqq, T):
    """Per-row objective ||Wh X_q - W X_t||^2 minus its Wh-free constant: Wh H_qq Wh^T - 2 Wh.T, T = W H_tq. [E,R]"""
    return ((Wh @ Hqq) * Wh).sum(-1) - 2 * (Wh * T).sum(-1)


def refit_scales(codes, s, cb, grp, Hqq, T):
    """Exact per-row LS for the group scales with the codes held fixed (the full-H objective of pv_energy).
    group_scales' 3-iter refine re-assigns codes to the nearest centroid, which would undo the flips.
    codes [E,R,K/2] long, s [E,R,ng]. A row keeps its old scales unless the new f16 ones are positive and lower."""
    Q = cb[codes].flatten(-2)                                   # [E,R,K] unscaled
    ng = s.shape[-1]
    idx = [(grp == g).nonzero()[:, 0] for g in range(ng)]
    A = Q.new_zeros(*Q.shape[:2], ng, ng)
    c = Q.new_zeros(*Q.shape[:2], ng)
    for g, ig in enumerate(idx):
        P = Q[..., ig] @ Hqq[:, ig, :]                          # [E,R,K]
        for g2, ig2 in enumerate(idx):
            A[..., g, g2] = (P[..., ig2] * Q[..., ig2]).sum(-1)
        c[..., g] = (Q[..., ig] * T[..., ig]).sum(-1)
    A = (A + A.transpose(-1, -2)) / 2
    s_new = torch.linalg.solve_ex(A, c[..., None])[0][..., 0].half().float()  # singular rows -> rejected below
    en = lambda sv: (sv[..., None, :] @ A @ sv[..., :, None])[..., 0, 0] - 2 * (sv * c).sum(-1)
    ok = torch.isfinite(s_new).all(-1) & (s_new > 1e-10).all(-1) & (en(s_new) < en(s))
    return torch.where(ok[..., None], s_new, s)


def flip_refine(W, Hqq, Htq, codes, s, cb, grp, passes=3, nn=4):
    """Coordinate descent over pair-VQ indices in Hessian space, alternating with refit_scales.
    Minimizes ||Wh X_q - W X_t||_F^2 (+ damping folded into Hqq/Htq): the student's quantized inputs X_q
    against the teacher's inputs X_t, so it repairs both GPTQ's greedy rounding and cross-layer drift.
    W [E,R,K] teacher weights, Hqq = X_q^T X_q, Htq = X_t^T X_q [E,K,K], all in the (rotated) code basis.
    codes [E,R,K/2], s [E,R,ng]. Each pair tries its centroid's nn nearest codebook neighbours, all rows at once.
    Returns (codes uint8, scales f16, energy before [E,R], energy after [E,R], accepted flips)."""
    E, R, K = W.shape
    grp = grp.to(W.device)
    gl = grp.tolist()
    T = W @ Htq
    d = torch.cdist(cb, cb)
    d.fill_diagonal_(float('inf'))
    nbr = d.topk(min(nn, len(cb) - 1), largest=False).indices  # [k, nn]
    codes, s = codes.long().clone(), s.float().clone()
    deq = lambda: cb[codes].flatten(-2) * s[..., grp]
    f0 = pv_energy(deq(), Hqq, T)
    flips = 0
    for _ in range(passes):
        Rm = deq() @ Hqq - T                                    # half-gradient, kept exact under flips
        for j in range(K // 2):
            c0 = 2 * j
            assert gl[c0] == gl[c0 + 1], 'pairs never straddle scale groups'
            cur = codes[:, :, j]
            cand = nbr[cur]                                     # [E,R,nn]
            dl = (cb[cand] - cb[cur][:, :, None, :]) * s[:, :, gl[c0], None, None]  # [E,R,nn,2]
            Hb = Hqq[:, c0:c0 + 2, c0:c0 + 2]
            dE = 2 * (dl * Rm[:, :, None, c0:c0 + 2]).sum(-1) + torch.einsum('erci,eij,ercj->erc', dl, Hb, dl)
            best, bi = dE.min(-1)
            acc = best < 0
            n_acc = int(acc.sum())
            if not n_acc:
                continue
            step = dl.gather(2, bi[:, :, None, None].expand(E, R, 1, 2))[:, :, 0] * acc[..., None]
            Rm += step @ Hqq[:, c0:c0 + 2, :]
            codes[:, :, j] = torch.where(acc, cand.gather(2, bi[..., None])[..., 0], cur)
            flips += n_acc
        s = refit_scales(codes, s, cb, grp, Hqq, T)
    return codes.to(torch.uint8), s.half(), f0, pv_energy(deq(), Hqq, T), flips


def _test_flip():
    """flip_refine: dE is exact, the objective never rises, and with no tokens (H = lam I) it is plain MSE."""
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    E, R, K, N = 2, 32, 256, 600
    W = torch.randn(E, R, K, device=dev)
    Xt = torch.randn(E, N, K, device=dev) * torch.linspace(0.3, 2, K, device=dev)
    Xq = Xt + 0.3 * torch.randn_like(Xt)                     # drifted student inputs
    lam = 0.05 * (Xq.pow(2).sum(1).mean(-1))[:, None, None] * torch.eye(K, device=dev)
    Hqq, Htq = Xq.transpose(1, 2) @ Xq + lam, Xt.transpose(1, 2) @ Xq + lam
    true = lambda Wh: ((Wh @ Xq.transpose(1, 2) - W @ Xt.transpose(1, 2)) ** 2).sum() + \
        (lam[:, :1, :1] * (Wh - W) ** 2).sum()
    for codec in ('pv2', 'pv3'):
        grp, cb = xcoal_groups(K, codec), gauss_codebook(PV_K[codec], dev)
        Q0, codes, sc = gptq(W, Hqq, codec, grp, cb)       # GPTQ on X_q alone (what P4 does)
        deq = lambda c, sv: cb[c.long()].flatten(-2) * sv.float()[..., grp]
        # dE formula vs brute force for one flip
        T = W @ Htq
        Wh = deq(codes, sc)
        c2 = codes.clone()
        c2[0, 3, 5] = (c2[0, 3, 5].long() + 1) % PV_K[codec]
        Wh2 = deq(c2, sc)
        dl = (Wh2 - Wh)[0, 3, 10:12]
        Rm = Wh @ Hqq - T
        dE = 2 * dl @ Rm[0, 3, 10:12] + dl @ Hqq[0, 10:12, 10:12] @ dl
        brute = pv_energy(Wh2, Hqq, T)[0, 3] - pv_energy(Wh, Hqq, T)[0, 3]
        assert torch.allclose(dE, brute, rtol=1e-3, atol=1e-2), (dE, brute)
        codes1, s1, f0, f1, flips = flip_refine(W, Hqq, Htq, codes, sc, cb, grp)
        t0, t1 = true(Q0).item(), true(deq(codes1, s1)).item()
        print(f'flip {codec}: objective {t0:.4g} -> {t1:.4g} ({100 * (1 - t1 / t0):.1f}% lower), {flips} flips')
        assert (f1 <= f0 + 1e-3 * f0.abs()).all() and t1 < t0
    # no tokens: H_qq = H_tq = lam I -> plain weight MSE; every flip must lower ||Wh - W||^2
    Hl = torch.eye(K, device=dev).expand(E, K, K).contiguous()
    grp, cb = xcoal_groups(K, 'pv2'), gauss_codebook(16, dev)
    _, codes, sc = rtn(W, 'pv2', grp, cb)
    codes1, s1, _, _, _ = flip_refine(W, Hl, Hl, codes, sc, cb, grp)
    mse = lambda c, sv: ((cb[c.long()].flatten(-2) * sv.float()[..., grp] - W) ** 2).sum().item()
    assert mse(codes1, s1) <= mse(codes, sc) * (1 + 1e-4)
    print('flip test ok')


def _test_gptq_nonpd():
    """gptq must not raise on a non-PD Hessian: damping escalates per offending expert (layer-13 failure)."""
    torch.manual_seed(0)
    E, R, K = 2, 8, 128
    H = torch.eye(K).repeat(E, 1, 1)
    H[0, 5, 5] = -1.0                                  # non-PD even after the 0.08 mean-diagonal damping
    W = torch.randn(E, R, K)
    Q, codes, s = gptq(W, H, 'pv2', xcoal_groups(K, 'pv2'), gauss_codebook(16, 'cpu'))
    assert torch.isfinite(Q).all() and torch.isfinite(s).all()
    print('gptq non-PD damping test ok')


def _test_u8_scales():
    """u8_scales: what the format costs in weight space, not in scale space. With realistic per-group scales
    (a row's groups within ~an order of magnitude, as in a real weight matrix) the reconstructed weights move well
    under 1%; a pathologically small group is inflated up to one grid step of the row max, which is bounded."""
    torch.manual_seed(0)
    for K in (2048, 512):
        R, ng = 64, K // G
        W = torch.randn(R, K)                                  # one tensor row-of-groups like a real projection
        s = W.reshape(R, ng, G).abs().amax(-1, keepdim=True) / 7.0   # q8r-style group scale
        q = torch.clamp(torch.round(W.reshape(R, ng, G) / s), -128, 127)   # same integer codes for both formats
        Wh_fp16 = (q * s).reshape(R, K)
        s8 = u8_scales(s.squeeze(-1)[:, :, None].expand(R, ng, 1) * 0 + s)[..., 0]
        Wh_u8 = (q * s8[:, :, None]).reshape(R, K)
        rel = ((Wh_u8 - Wh_fp16).norm() / Wh_fp16.norm()).item()
        print(f'K {K}: weight rel err {rel:.2e}, scale bits {scale_bpw(K, "fp16"):.4f} -> '
              f'{scale_bpw(K, "u8"):.4f} per weight')
        assert rel < 0.01, f'u8 scales must not move the weights by {rel:.3f}'
        assert scale_bpw(K, 'u8') < scale_bpw(K, 'fp16')
    # bounded worst case: a group 1000x below its row max gets the smallest grid step, never zero, never more
    s = torch.tensor([[[1.0, 1e-3]]])              # one row, two groups -> one shared super-scale
    s8 = u8_scales(s)
    step = s8[..., 0:1].float() * 0 + (1.0 / 255.0)
    assert torch.allclose(s8[..., :1], torch.tensor([[1.0]]), atol=1e-3)
    assert torch.allclose(s8[..., 1:], step, atol=1e-6), (s8, step)
    print(f'row-max group {s8[..., 0].item():.4f}, tiny group floored to {s8[..., 1].item():.5f} (= one step)')
    # dead rows and rows below fp16's range store s_row == 0: they must decode to 0, never inf/NaN (a real pack
    # had 3 dead rows in linear_attn.in_proj_a plus one sub-fp16 row, which NaN'd the eval6 stream at 09:13)
    s = torch.tensor([[[0.0, 0.0], [1e-9, 2e-9], [1e-6, 0.0]]])
    s8 = u8_scales(s)
    assert torch.isfinite(s8).all() and (s8 == 0).all(), s8
    print('u8 scale selftest ok')


def _selftest():
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    E, R, K = 2, 64, 512
    W = torch.randn(E, R, K, device=dev)
    X = torch.randn(E, 4096, K, device=dev) * torch.linspace(0.2, 3, K, device=dev)
    H = X.transpose(1, 2) @ X
    s = signs(K, 7, dev)
    assert torch.allclose(unrot(rot(W, s), s), W, atol=1e-4)
    Hr = rot_hessian(H, s)
    Wr = rot(W, s)
    ref = lambda Wh: (((W - Wh) @ X.transpose(1, 2)) ** 2).mean() / ((W @ X.transpose(1, 2)) ** 2).mean()
    for codec in ('q6r', 'nf4b', 'pv3', 'pv25', 'pv2'):
        grp = xcoal_groups(K, codec)
        # verify stable argsort keeps (2i, 2i+1) adjacent
        order = torch.argsort(grp, stable=True)
        assert (order[1::2] - order[0::2] == 1).all(), f'pair broken for {codec}'
        cb = gauss_codebook(PV_K[codec], dev) if codec in PV_K else None
        Qg, codes, sc = gptq(Wr, Hr, codec, grp, cb)
        Qr, _, _ = rtn(Wr, codec, grp, cb)
        eg, er = ref(unrot(Qg, s)).item(), ref(unrot(Qr, s)).item()
        print(f'{codec}: rtn {er:.5f} gptq {eg:.5f}')
        assert eg < er, codec
    for Ktest in (512, 2048, 4096, 1536):
        for codec in ('q6r', 'nf4b', 'pv2', 'pv25', 'pv3'):
            g = xcoal_groups(Ktest, codec)
            assert torch.bincount(g).eq(128).all(), (Ktest, codec)
    print('selftest ok')


if __name__ == '__main__':
    _selftest()
    _test_flip()
    _test_gptq_nonpd()
    _test_u8_scales()
