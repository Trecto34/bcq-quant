"""CPU-only tests and latency benchmark for exact FP64 Cholesky in GPTQ.

Run with: ~/bcq/.venv/bin/python tests/test_cholesky_fp64.py
"""
import contextlib
import io
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import bcq_codecs as C  # noqa: E402
import bcq_quant as Q  # noqa: E402


def _ref_3pass_fp64(H, lam):
    E, K, _ = H.shape
    H64 = 0.5 * (H.double() + H.double().transpose(-1, -2))
    H64 = H64 + torch.diag_embed(lam.double()[:, None].expand(E, K))
    L = torch.linalg.cholesky(H64)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True)


def _inv_residual(U, H, lam):
    """Relative Frobenius residual ||U^T U (H + diag(lam)) - I||_F / sqrt(E*K)."""
    E, K, _ = H.shape
    Hd = 0.5 * (H.double() + H.double().transpose(-1, -2))
    Hd.diagonal(dim1=-2, dim2=-1).add_(lam.double()[:, None])
    Ud = U.double()
    prod = Ud.transpose(-1, -2) @ Ud @ Hd
    eye = torch.eye(K, dtype=torch.float64)
    return (prod - eye).norm().item() / (E * K) ** 0.5


def test_well_conditioned_parity():
    torch.manual_seed(0)
    E, R, K = 4, 32, 256
    X = torch.randn(E, 1024, K) * torch.linspace(0.5, 2.0, K)
    H = X.transpose(-1, -2) @ X
    lam = 0.08 * torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)

    U32 = C.cholesky_upper_inv(H, lam, fp64=False)
    U64 = C.cholesky_upper_inv(H, lam, fp64=True, fp64_device='cpu')
    Uref = _ref_3pass_fp64(H, lam).float()

    assert U64.dtype == H.dtype and U64.device == H.device
    assert torch.isfinite(U64).all()
    assert torch.allclose(U64, torch.triu(U64)), 'U64 must be upper triangular'
    assert (torch.diagonal(U64, dim1=-2, dim2=-1) > 0).all(), 'diagonal of U64 must be positive'

    rel_64_vs_ref = (U64 - Uref).norm().item() / Uref.norm().item()
    rel_64_vs_32 = (U64 - U32).norm().item() / U32.norm().item()
    assert rel_64_vs_ref < 1e-6, f'FP64 rev-chol drifted from 3-pass FP64: {rel_64_vs_ref:.3e}'
    assert rel_64_vs_32 < 1e-4, f'FP64 vs FP32 parity too loose on well-conditioned H: {rel_64_vs_32:.3e}'

    # End-to-end GPTQ parity across codecs
    W = torch.randn(E, R, K)
    for codec in ('nf4b', 'pv2', 'pv3', 'q6r'):
        grp = C.xcoal_groups(K, codec)
        cb = C.gauss_codebook(C.PV_K[codec], 'cpu') if codec in C.PV_K else None
        Q32, c32, s32 = C.gptq(W, H, codec, grp, cb=cb, damp=0.08, cholesky_fp64=False)
        Q64, c64, s64 = C.gptq(W, H, codec, grp, cb=cb, damp=0.08, cholesky_fp64=True, cholesky_fp64_device='cpu')
        assert torch.allclose(s32, s64), f'{codec}: scales differ'
        rel_q = (Q64 - Q32).norm().item() / Q32.norm().item()
        assert rel_q < 5e-3, f'{codec}: GPTQ well-conditioned parity rel={rel_q:.3e}'
    print(f'[PASS] well-conditioned parity: U64 vs ref={rel_64_vs_ref:.2e}, U64 vs U32={rel_64_vs_32:.2e}')


def test_ill_conditioned_stability_and_escalation():
    torch.manual_seed(42)
    E, R, K = 4, 32, 256
    # Construct PSD Hessians with cond ~ 1e7 using float64 ground truth, then store as float32
    # (mirrors real cold/rank-deficient MoE experts with tiny trailing eigenvalues).
    spec = torch.logspace(0.0, -7.0, K, dtype=torch.float64)
    Hs64 = []
    for _ in range(E):
        q, _ = torch.linalg.qr(torch.randn(K, K, dtype=torch.float64))
        Hs64.append((q * spec) @ q.T)
    H64 = torch.stack(Hs64)
    # Very small damping: enough for exact FP64 PD, tight enough to stress FP32 factorization.
    H_f32 = H64.float()
    lam = torch.full((E,), 1e-8, dtype=torch.float64)
    lam_f32 = lam.float()

    # Check exact FP64 vs FP32 inverse residual on the true FP64 matrix
    buf32, buf64 = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf32):
        U32 = C.cholesky_upper_inv(H_f32, lam_f32, fp64=False)
    with contextlib.redirect_stdout(buf64):
        U64 = C.cholesky_upper_inv(H_f32, lam, fp64=True, fp64_device='cpu')

    res32 = _inv_residual(U32, H_f32, lam_f32)
    res64 = _inv_residual(U64, H_f32, lam)
    esc32 = 'escalated damping' in buf32.getvalue()
    esc64 = 'escalated damping' in buf64.getvalue()
    assert not esc64, f'FP64 unexpectedly escalated damping: {buf64.getvalue()}'
    assert res64 <= res32 or res64 < 1e-4, f'FP64 residual {res64:.3e} worse than FP32 {res32:.3e}'

    # Direct FP64-input test: true cond ~ 1e10 where FP32 would lose all trailing precision or escalate
    spec10 = torch.logspace(0.0, -10.0, K, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(K, K, dtype=torch.float64))
    H_c10 = ((q * spec10) @ q.T)[None]
    lam_c10 = torch.tensor([1e-11], dtype=torch.float64)
    U_c10_64 = C.cholesky_upper_inv(H_c10, lam_c10, fp64=True, fp64_device='cpu')
    res_c10_64 = _inv_residual(U_c10_64, H_c10, lam_c10)
    assert res_c10_64 < 1e-5, f'FP64 on cond=1e10 failed: res={res_c10_64:.3e}'

    # Non-PD float32 Hessian induced by tiny asymmetry + negative noise: FP64 escalates selectively & cleanly.
    H_bad = torch.eye(K, dtype=torch.float32).repeat(3, 1, 1)
    H_bad[1, 10, 10] = -1.5   # needs 10x (lam=0.2 -> 2.0 -> 0.5)
    H_bad[2, 20, 20] = -15.0  # needs 100x (lam=0.2 -> 20.0 -> 5.0)
    lam_bad = torch.full((3,), 0.2, dtype=torch.float32)
    buf_esc = io.StringIO()
    with contextlib.redirect_stdout(buf_esc):
        U_esc = C.cholesky_upper_inv(H_bad, lam_bad, fp64=True, fp64_device='cpu')
    assert torch.isfinite(U_esc).all()
    assert 'escalated damping on 2 non-PD expert(s)' in buf_esc.getvalue(), buf_esc.getvalue()
    # Expert 0 was healthy and must match exact identity inverse factor (1 / sqrt(1.2))
    expected_e0 = torch.eye(K) / (1.2 ** 0.5)
    assert torch.allclose(U_esc[0], expected_e0, atol=1e-6), 'healthy expert corrupted by escalation'
    # Expert 1 escalated to EXACT 10x (diag = -1.5 + 2.0 = 0.5), NOT 11x
    assert abs(U_esc[1, 10, 10].item() - (0.5 ** -0.5)) < 1e-5, U_esc[1, 10, 10].item()
    # Expert 2 escalated to EXACT 100x (diag = -15.0 + 20.0 = 5.0), NOT 111x
    assert abs(U_esc[2, 20, 20].item() - (5.0 ** -0.5)) < 1e-5, U_esc[2, 20, 20].item()

    # Weighted GPTQ reconstruction error on ill-conditioned H (~1e7) + skew-symmetric FP32 drift.
    # At damp=0.01 (realistic GPTQ regime), FP32 fails its un-symmetrized Cholesky and falsely escalates
    # damping to 10x-100x, while FP64 symmetrizes first, avoids escalation, and matches the clean Hessian.
    W = torch.randn(E, R, K)
    grp = C.xcoal_groups(K, 'pv3')
    cb = C.gauss_codebook(C.PV_K['pv3'], 'cpu')
    noise = torch.randn_like(H_f32)
    skew = 1e-4 * (noise - noise.transpose(-1, -2))  # pure skew-symmetric drift (0 after symmetrizing)
    H_ill = H_f32 + skew
    damp_test = 0.01
    buf_g32, buf_g64 = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_g32):
        Qg32, _, _ = C.gptq(W, H_ill, 'pv3', grp, cb=cb, damp=damp_test, cholesky_fp64=False)
    with contextlib.redirect_stdout(buf_g64):
        Qg64, _, _ = C.gptq(W, H_ill, 'pv3', grp, cb=cb, damp=damp_test, cholesky_fp64=True, cholesky_fp64_device='cpu')
    esc_g32 = 'escalated damping' in buf_g32.getvalue()
    esc_g64 = 'escalated damping' in buf_g64.getvalue()
    werr = lambda Wh: (((Wh - W).double() @ H64) * (Wh - W).double()).sum().item()
    e32, e64 = werr(Qg32), werr(Qg64)
    assert torch.isfinite(Qg64).all()
    assert esc_g32 and not esc_g64, f'expected FP32 to escalate and FP64 not to (g32={esc_g32}, g64={esc_g64})'
    assert e64 < e32, f'FP64 GPTQ weighted error {e64:.4e} not lower than FP32 {e32:.4e}'

    # Purely symmetric ill-conditioned H (~1e7): FP64 on skew-drifted H must match clean symmetric H exactly.
    with contextlib.redirect_stdout(io.StringIO()):
        Qs32, _, _ = C.gptq(W, H_f32, 'pv3', grp, cb=cb, damp=damp_test, cholesky_fp64=False)
    with contextlib.redirect_stdout(io.StringIO()):
        Qs64, _, _ = C.gptq(W, H_f32, 'pv3', grp, cb=cb, damp=damp_test, cholesky_fp64=True, cholesky_fp64_device='cpu')
    es32, es64 = werr(Qs32), werr(Qs64)
    assert torch.isfinite(Qs64).all()
    assert abs(e64 - es64) < 1e-6 * es64, f'FP64 failed to cancel skew drift: {e64} vs {es64}'

    # Dead diagonal columns stay zeroed in GPTQ
    H_dead = H_f32.clone()
    H_dead[0, 3, 3] = 0.0
    H_dead[0, 4, 4] = -0.1
    Qd, _, _ = C.gptq(W, H_dead, 'nf4b', C.xcoal_groups(K, 'nf4b'), damp=0.08, cholesky_fp64=True)
    assert (Qd[0, :, 3] == 0).all() and (Qd[0, :, 4] == 0).all()

    print(f'[PASS] ill-conditioned (cond~1e7): res32={res32:.2e} (esc={esc32}) vs res64={res64:.2e} (esc={esc64}), '
          f'cond~1e10 res64={res_c10_64:.2e}')
    print(f'       skew-drift GPTQ (damp={damp_test}) weighted err: fp32={e32:.4g} (esc={esc_g32}) vs '
          f'fp64={e64:.4g} (esc={esc_g64}); sym ill-cond: fp32={es32:.4g} vs fp64={es64:.4g}')


def test_fail_loudly_and_validation():
    K = 64
    H_ok = torch.eye(K).repeat(2, 1, 1)
    lam_ok = torch.full((2,), 0.08)

    for bad_val in (float('nan'), float('inf'), float('-inf')):
        H_bad = H_ok.clone()
        H_bad[1, 3, 7] = bad_val
        try:
            C.cholesky_upper_inv(H_bad, lam_ok, fp64=True, fp64_device='cpu')
            raise AssertionError(f'expected AssertionError for H containing {bad_val}')
        except AssertionError as exc:
            assert 'non-finite H' in str(exc) and '[1]' in str(exc), str(exc)

        lam_bad = lam_ok.clone()
        lam_bad[0] = bad_val
        try:
            C.cholesky_upper_inv(H_ok, lam_bad, fp64=True, fp64_device='cpu')
            raise AssertionError(f'expected AssertionError for lam containing {bad_val}')
        except AssertionError as exc:
            assert 'non-finite damping' in str(exc) and '[0]' in str(exc), str(exc)

    # Zero damping on truly indefinite matrix must fail loudly after 1000x escalation
    H_indef = H_ok.clone()
    H_indef[0, 0, 0] = -1.0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            C.cholesky_upper_inv(H_indef, torch.zeros(2), fp64=True, fp64_device='cpu')
        raise AssertionError('expected AssertionError for indefinite H with zero damping')
    except AssertionError as exc:
        assert 'still not positive-definite' in str(exc), str(exc)

    # Invalid fp64_device must raise ValueError
    try:
        C.cholesky_upper_inv(H_ok, lam_ok, fp64=True, fp64_device='tpu')
        raise AssertionError('expected ValueError for invalid fp64_device')
    except ValueError:
        pass

    # Non-3D / non-square H must fail loudly
    try:
        C.cholesky_upper_inv(torch.eye(K), torch.tensor(0.08), fp64=True)
        raise AssertionError('expected AssertionError for 2D H')
    except AssertionError:
        pass
    print('[PASS] fail-loudly on NaN/Inf, zero-damp non-PD, bad device, bad shape')


def test_cli_flags():
    saved_gptq = Q.cmd_gptq
    try:
        got = {}
        Q.cmd_gptq = lambda a: got.update(vars(a))
        sys.argv = ['bcq_quant.py', 'gptq']
        Q.main()
        assert got['cholesky_fp64'] is False and got['cholesky_fp64_device'] == 'cpu', got

        got.clear()
        sys.argv = ['bcq_quant.py', 'gptq', '--cholesky-fp64', '--cholesky-fp64-device', 'gpu']
        Q.main()
        assert got['cholesky_fp64'] is True and got['cholesky_fp64_device'] == 'gpu', got

        got.clear()
        sys.argv = ['bcq_quant.py', '--preset', 'bcq-s', 'gptq', '--cholesky-fp64']
        Q.main()
        assert got['alloc'] == 'alloc_bcq_s' and got['cholesky_fp64'] is True and got['cholesky_fp64_device'] == 'cpu', got
    finally:
        Q.cmd_gptq = saved_gptq
    print('[PASS] CLI flags plumbing (--cholesky-fp64, --cholesky-fp64-device)')


def benchmark_cpu_fp64():
    print('\nCPU Cholesky latency benchmark (torch threads={}, cpus={}):'.format(
        torch.get_num_threads(), os.cpu_count()))
    torch.manual_seed(0)
    est_40L = {'fp32_3p': 0.0, 'fp64_3p': 0.0, 'fp64_rev': 0.0}
    for K, batches, reps in ((512, (1, 8, 32), 3), (2048, (1, 4, 16), 1)):
        for E in batches:
            X = torch.randn(E, K + 64, K, dtype=torch.float32)
            H = X.transpose(-1, -2) @ X
            lam = 0.08 * torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)

            def run_fp64_3p(H=H, lam=lam):
                E_, K_, _ = H.shape
                Hd = 0.5 * (H.double() + H.double().transpose(-1, -2))
                Hd.diagonal(dim1=-2, dim2=-1).add_(lam.double()[:, None])
                L = torch.linalg.cholesky(Hd)
                Hinv = torch.cholesky_inverse(L)
                return torch.linalg.cholesky(Hinv, upper=True).float()

            times = {}
            for name, fn in (
                ('fp32_3p', lambda: C.cholesky_upper_inv(H, lam, fp64=False)),
                ('fp64_3p', run_fp64_3p),
                ('fp64_rev', lambda: C.cholesky_upper_inv(H, lam, fp64=True, fp64_device='cpu')),
            ):
                fn()  # warmup
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                times[name] = (time.perf_counter() - t0) / reps * 1000.0
            print(f'  K={K:4d} E={E:2d}: '
                  f'fp32_3p={times["fp32_3p"]:7.1f}ms ({times["fp32_3p"]/E:5.1f}/e) | '
                  f'fp64_3p={times["fp64_3p"]:7.1f}ms ({times["fp64_3p"]/E:5.1f}/e) | '
                  f'fp64_rev={times["fp64_rev"]:7.1f}ms ({times["fp64_rev"]/E:5.1f}/e)')
            # Use largest batch for 40-layer x 256-expert estimate
            if E == batches[-1]:
                for k, v in times.items():
                    est_40L[k] += (v / E) * 40 * 256 / 1000.0
    print(f'  Est. total 40L x 256E expert Cholesky (K=512 + K=2048): '
          f'fp32_3p={est_40L["fp32_3p"]:.1f}s | fp64_3p={est_40L["fp64_3p"]:.1f}s | '
          f'fp64_rev={est_40L["fp64_rev"]:.1f}s')


def test_fp32_inverse_fallback():
    """A PD H whose FP32 inverse is not PD (Candidate B, layer 1) is redone in FP64; other experts stay bit-identical."""
    H = []
    for seed in (0, 2):
        torch.manual_seed(seed)
        v = torch.randn(1, 128)
        H.append(v.T @ v)
    H = torch.stack(H)
    lam = 1e-6 * torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)
    L, info = torch.linalg.cholesky_ex(H + torch.diag_embed(lam[:, None].expand(2, 128)))
    assert not info.any()
    ref, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
    assert info[0] == 0 and info[1] != 0, info       # the case this test is about
    U = C.cholesky_upper_inv(H, lam)
    assert torch.isfinite(U).all() and (torch.diagonal(U, dim1=-2, dim2=-1) > 0).all()
    assert torch.equal(U[0], ref[0])
    assert torch.equal(U.triu(), U)
    print('fp32 inverse fallback ok')


if __name__ == '__main__':
    test_fp32_inverse_fallback()
    test_well_conditioned_parity()
    test_ill_conditioned_stability_and_escalation()
    test_fail_loudly_and_validation()
    test_cli_flags()
    benchmark_cpu_fp64()
    print('\nALL cholesky_fp64 TESTS OK')
