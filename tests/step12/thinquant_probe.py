#!/usr/bin/env python3
"""Step 1.2 prototype: ThinQuant-style thin subspace rotation learning vs fixed WHT-32.

Implements the exact ThinQuant reduction from arXiv:2609.36120v1:
  Algorithm 1 activation selection (random Gaussian extreme directions),
  QR U = Q_U S -> thin ADMM on V in St(d,r) minimizing ||C_d V S||_4^4
  (Z/W/V closed-form updates + duals), then orthogonal completion to a full R.
It compares activation-weighted RTN quantization error on one layer/projection against
the existing fixed random-sign WHT-32 rotation, and records timing / VRAM / state bytes.
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
import bcq_quant as Q  # noqa: E402
import bcq_codecs as C  # noqa: E402


def select_activations(X, B, M, seed, dev):
    """Algorithm 1: keep the B rows that most often maximize |g^T x| over M Gaussian directions."""
    N, d = X.shape
    g = torch.Generator(device=dev).manual_seed(seed)
    G = torch.randn(M, d, generator=g, device=dev)
    scores = (X.to(dev) @ G.T).abs()
    idx = scores.argmax(0)  # [M]
    counts = torch.bincount(idx, minlength=N)
    top = torch.argsort(counts, descending=True, stable=True)[:min(B, N)]
    return top.cpu()


def prox_l4(a, rho, iters=15):
    """prox_{||.||_4^4/rho}(a): unique real root of 4 z^3 + rho (z-a)=0."""
    z = a.clone()
    for _ in range(iters):
        f = 4.0 * z.pow(3) + rho * (z - a)
        fp = 12.0 * z.pow(2) + rho
        z = z - f / fp
    return z


def center(A):
    # C_d A = A - column mean broadcast (acts across the d coordinate rows)
    return A - A.mean(0, keepdim=True)


def learn_thin_rotation(X_sel, rho_mult=1.0, iters=80, V0=None, verbose=False):
    """ADMM from eqs (24)-(28) for V in St(d,r) minimizing ||C_d V S||_4^4.

    X_sel is [B, d] rows (the selected activations, columns U = X_sel.T = [d, B]).
    V0 optionally [d, r] orthonormal initial point (e.g. fixed WHT-32 basis).
    """
    U = X_sel.T.contiguous()                       # [d, B]
    d, B = U.shape
    Q_U, S = torch.linalg.qr(U, mode="reduced")    # [d,r], [r,B]
    r = Q_U.shape[1]
    if V0 is None:
        V = Q_U.clone()
    else:
        V = V0.to(U.device, torch.float32)
        # re-orthonormalize defensively
        V, _ = torch.linalg.qr(V, mode="reduced")
    W = V @ S
    Z = center(W)
    Lam = torch.zeros_like(W)
    Gam = torch.zeros_like(Z)
    rho = rho_mult * 10.0 * center(U).pow(2).sum().item() / max(d * B, 1)
    rho = max(rho, 1e-6)
    trace = []
    for it in range(iters):
        Z = prox_l4(center(W) + Gam, rho)
        M = V @ S + Lam + center(Z - Gam)
        # (I - C/2) = (I + mean-projector)/2
        W = 0.5 * (M + M.mean(0, keepdim=True))
        A = (W - Lam) @ S.T                        # [d,r]
        P, _, Qh = torch.linalg.svd(A, full_matrices=False)
        V = P @ Qh
        Lam = Lam + V @ S - W
        Gam = Gam + center(W) - Z
        if it == 0 or it == iters - 1 or (it + 1) % 20 == 0:
            objs = center(V @ S).pow(4).sum().item()
            trace.append({"iter": it + 1, "obj_l4": objs})
            if verbose:
                print(f"  ADMM iter {it + 1}: obj {objs:.6g}", flush=True)
    return V, Q_U, S, B, r, trace


def complete_rotation(Q_U, V, seed=0):
    """Complete V = R Q_U to an orthogonal d x d R (random Gaussian complement, then det +1)."""
    d, r = Q_U.shape
    if r == d:
        R = V @ Q_U.T
    else:
        g = torch.Generator(device=Q_U.device).manual_seed(seed)
        Qp, _ = torch.linalg.qr(torch.cat([Q_U, torch.randn(d, d - r, generator=g, device=Q_U.device)], 1))
        Vp, _ = torch.linalg.qr(torch.cat([V, torch.randn(d, d - r, generator=g, device=Q_U.device)], 1))
        R = Vp @ Qp.T
    if torch.linalg.det(R) < 0:
        R[:, -1] *= -1
    return R


def wht_rotation(K, seed, dev):
    """R0 such that C.rot(W, s) = W @ R0; s is the same random-sign vector as C.signs."""
    s = C.signs(K, seed, dev)
    H32 = C._h32(dev)
    Hblk = torch.block_diag(*([H32] * (K // 32))).to(dev)
    return s[:, None] * Hblk, s  # R0 = diag(s) @ blockdiag(H32)


def capture_layer_activations(L, src, work, n_rows=4, bs=2, proj="gate_up", experts=16):
    import torch.nn.functional as Fn
    corp = torch.load(f"{work}/corpus.pt", map_location="cpu")
    lm = Q.LM(src)
    layer = lm.load_layer(L)
    cap = []
    ex = layer.mlp.experts
    orig = ex.forward
    sel_exp = set(range(min(experts, ex.num_experts)))

    def hook(hidden, top_k_index, top_k_weights):
        if proj == "gate_up":
            cap.append(hidden.detach().reshape(-1, hidden.shape[-1]).cpu())
        else:
            # collect the activated expert intermediate a = act(gate)*up feeding down_proj
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
            tok_all = order // top_k_index.shape[1]
            start = 0
            hflat = hidden.reshape(-1, hidden.shape[-1])
            for e, n in enumerate(counts):
                if n and e in sel_exp:
                    tok = tok_all[start:start + n]
                    x = hflat[tok]
                    g, u = Fn.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
                    a = (ex.act_fn(g) * u).detach().float().cpu()
                    cap.append(a)
                start += n
        return orig(hidden, top_k_index, top_k_weights)

    ex.forward = hook
    ids = corp["calib"][:n_rows]
    try:
        with torch.no_grad():
            h = lm.embed_ids(ids)
            for b in range(0, len(ids), bs):
                lm.run_layer(layer, h[b:b + bs].to(lm.dev), ids[b:b + bs].to(lm.dev))
    finally:
        ex.__dict__.pop("forward", None)
    X = torch.cat(cap, 0).float()  # gate_up: hidden rows; down: expert intermediate rows
    if proj == "gate_up":
        W3 = ex.gate_up_proj.detach().float()
    else:
        W3 = ex.down_proj.detach().float()
    return lm, layer, X, W3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/bcq/src"))
    ap.add_argument("--work", default=os.path.expanduser("~/bcq/work-cal4a"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--proj", choices=("gate_up", "down"), default="gate_up")
    ap.add_argument("--codec", default="pv2")
    ap.add_argument("--rows", type=int, default=4, help="calib rows to collect activations")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--B", type=int, default=512, help="selected activations (ThinQuant budget)")
    ap.add_argument("--M", type=int, default=512, help="random Gaussian directions")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--eval-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "ThinQuant probe expects CUDA (RTX 3080)"
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lm, layer, X, W3 = capture_layer_activations(a.layer, a.src, a.work, a.rows, a.bs, a.proj, a.experts)
    t_capture = time.time() - t0
    E, R, K = W3.shape
    assert K % 32 == 0
    # capture split: last 1/rows fraction for held-out output-error evaluation
    n_eval = min(a.eval_tokens, X.shape[0] // max(a.rows, 1))
    X_cal = X[:-n_eval]
    X_eval = X[-n_eval:]
    if X_cal.shape[0] < a.B:
        raise SystemExit(f"not enough calibration rows {X_cal.shape[0]} < B={a.B}")
    t1 = time.time()
    idx = select_activations(X_cal, a.B, a.M, seed=0, dev=dev)
    X_sel = X_cal[idx].to(dev)
    t_select = time.time() - t1
    Q_U, _, _, B, r, _ = None, None, None, 0, 0, []
    # WHT-32 baseline rotation (R0 = diag(s) blockdiag(H32))
    R0, s = wht_rotation(K, Q.layer_seed(a.layer, K), dev)
    # ThinQuant starts from identity on the selected subspace? Start from WHT-32 basis for a
    # like-for-like refinement; also report objective of fixed WHT-32 on the same selected set.
    V0 = R0.T @ torch.linalg.qr(X_sel.T, mode="reduced")[0]  # column transform R_col=R0.T
    t2 = time.time()
    V, Q_U, S, B, r, trace = learn_thin_rotation(X_sel, iters=a.iters, V0=V0, verbose=a.verbose)
    t_admm = time.time() - t2
    R_col = complete_rotation(Q_U, V, seed=0)      # column-transform convention
    # rotation state footprint: selected U, S, V, W/Z, full R_col (fp32)
    state_bytes = (K * B + r * B + K * r + K * r + 2 * K * B + K * K) * 4
    # Quantization error on held-out activations, subset of experts
    n_exp = min(a.experts, E)
    W = W3[:n_exp].to(dev)
    Xe = X_eval.to(dev)
    grp = C.xcoal_groups(K, a.codec).to(dev)
    cb = C.gauss_codebook(C.PV_K[a.codec], dev)
    with torch.no_grad():
        def err_for(mode):
            out = []
            for e in range(n_exp):
                We = W[e]
                if mode == "wht":
                    Wr = C.rot(We, s)
                    Qe, _, _ = C.rtn(Wr[None], a.codec, grp, cb)
                    What = C.unrot(Qe[0], s)
                else:
                    Wr = We @ R_col.T
                    Qe, _, _ = C.rtn(Wr[None], a.codec, grp, cb)
                    What = Qe[0] @ R_col
                num = ((What - We) @ Xe.T).pow(2).sum().item()
                den = (We @ Xe.T).pow(2).sum().item()
                out.append(num / max(den, 1e-30))
            return out
        e_wht = err_for("wht")
        e_thin = err_for("thin")
    # activation outlier objective on selected set: ||C R U||_4^4
    with torch.no_grad():
        obj_wht = center(R0.T @ X_sel.T).pow(4).sum().item()
        obj_thin = center(R_col @ X_sel.T).pow(4).sum().item()
        # outlier kurtosis / max activation before vs after
        def act_stats(Y):
            return {"max_abs": Y.abs().max().item(), "l4": Y.pow(4).mean().sqrt().item()}
        stats_wht = act_stats(X_sel @ R0)
        stats_thin = act_stats((X_sel @ R_col.T).T)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    out = {
        "step": "1.2",
        "method": "ThinQuant thin ADMM subspace rotation (arXiv:2609.36120v1 eqs 24-28) vs fixed random-sign WHT-32",
        "layer": a.layer, "projection": a.proj, "codec": a.codec,
        "experts_tested": n_exp, "d": K, "B_selected": int(B), "rank_r": int(r),
        "iters": a.iters, "selection_M": a.M,
        "timing_s": {"activation_capture": round(t_capture, 2), "selection": round(t_select, 2),
                     "admm": round(t_admm, 2), "total": round(time.time() - t0, 2)},
        "vram_gib": {"peak_allocated": round(peak_alloc, 3), "peak_reserved": round(peak_res, 3)},
        "rotation_state_bytes": int(state_bytes),
        "rotation_state_gib": round(state_bytes / 2**30, 5),
        "rotation_budget_gib": 0.51,
        "within_budget": bool(state_bytes / 2**30 <= 0.51),
        "admm_trace": trace,
        "objective_center_l4": {"wht32": obj_wht, "thinquant": obj_thin,
                                 "relative_change": (obj_thin - obj_wht) / max(obj_wht, 1e-30)},
        "activation_outlier_stats": {"wht32": stats_wht, "thinquant": stats_thin},
        "heldout_weighted_quant_error": {
            "wht32_mean": sum(e_wht) / len(e_wht), "thinquant_mean": sum(e_thin) / len(e_thin),
            "relative_change": (sum(e_thin) - sum(e_wht)) / max(sum(e_wht), 1e-30),
            "wht32_per_expert": e_wht, "thinquant_per_expert": e_thin,
        },
        "finite": bool(torch.isfinite(torch.tensor([obj_wht, obj_thin, sum(e_wht), sum(e_thin)])).all()),
    }
    s_out = json.dumps(out, indent=2) + "\n"
    if a.out:
        open(a.out, "w").write(s_out)
    print(s_out, end="")
    # clean layer GPU refs
    del lm, layer, W3, W, Xe


if __name__ == "__main__":
    main()
