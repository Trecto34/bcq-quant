"""CPU-only tests for SinkTokenPolicy (--exclude-sinks) in code/bcq_quant.py."""
import os
import subprocess
import sys
import types
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import bcq_codecs as C  # noqa: E402
import bcq_quant as Q  # noqa: E402


def test_build_sink_weights_and_cfg_ids():
    ids = torch.tensor([
        [10, 20, 248044, 30, 40],
        [99, 248044, 50, 60, 70],
    ], dtype=torch.long)
    w0 = Q.build_sink_weights(ids, special_ids=(248044,), sink_pos=1, sink_weight=0.0)
    expected = torch.tensor([
        [0.0, 1.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 1.0, 1.0],
    ])
    assert torch.equal(w0, expected), f'unexpected mask: {w0}'

    w2 = Q.build_sink_weights(ids, special_ids=(248044,), sink_pos=2, sink_weight=0.1)
    assert abs(float(w2[0, 1]) - 0.1) < 1e-6 and abs(float(w2[0, 3]) - 1.0) < 1e-6

    cfg = types.SimpleNamespace(bos_token_id=1, eos_token_id=[2, 248044, 1])
    assert Q._cfg_sink_ids(cfg) == (1, 2, 248044)
    print('[PASS] build_sink_weights & _cfg_sink_ids')


def test_hessian_outlier_rejection():
    torch.manual_seed(0)
    B, T, K, R = 4, 64, 128, 32
    ids = torch.randint(10, 1000, (B, T))
    ids[:, 32] = 248044  # mid-sequence document boundary BOS/EOS
    X = torch.randn(B, T, K)
    X_clean = X.clone()
    # Inject massive 200x attention-sink activation spike at pos 0 and BOS/EOS
    X[:, 0, 0] = 200.0
    X[:, 32, 1] = 200.0

    sw0 = Q.build_sink_weights(ids, (248044,), sink_pos=1, sink_weight=0.0).reshape(-1)
    Xf = X.reshape(-1, K)
    Xc = X_clean.reshape(-1, K)
    keep = sw0 > 0
    H_polluted = Xf.T @ Xf
    H_excluded = Xf[keep].T @ Xf[keep]
    H_oracle = Xc[keep].T @ Xc[keep]
    assert (H_excluded - H_oracle).abs().max().item() == 0.0

    # Weighted policy (w=0.1) matches exact outer-product weighting
    sw_frac = Q.build_sink_weights(ids, (248044,), sink_pos=1, sink_weight=0.1).reshape(-1)
    H_weighted = (Xf * sw_frac.sqrt()[:, None]).T @ (Xf * sw_frac.sqrt()[:, None])
    H_weighted_ref = (Xf.T * sw_frac[None, :]) @ Xf
    assert (H_weighted - H_weighted_ref).abs().max().item() < 1e-1  # float32 matmul vs ~1e5 scale

    # Verify GPTQ reconstruction error on non-sink tokens is substantially lower when sinks are excluded
    W = torch.randn(1, R, K)
    grp = C.xcoal_groups(K, 'pv2')
    cb = C.gauss_codebook(16, 'cpu')
    Q_pol, _, _ = C.gptq(W, H_polluted[None], 'pv2', grp, cb=cb, damp=0.08, cholesky_fp64=True)
    Q_exc, _, _ = C.gptq(W, H_excluded[None], 'pv2', grp, cb=cb, damp=0.08, cholesky_fp64=True)
    err_pol = ((W[0] - Q_pol[0]) @ Xc[keep].T).pow(2).mean().item()
    err_exc = ((W[0] - Q_exc[0]) @ Xc[keep].T).pow(2).mean().item()
    assert err_exc < err_pol * 0.85, f'expected sink exclusion win: exc={err_exc:.4f} vs pol={err_pol:.4f}'
    print(f'[PASS] sink outlier rejection: non-sink MSE polluted={err_pol:.4f} -> excluded={err_exc:.4f} ({100*(1-err_exc/err_pol):.1f}% lower)')


def test_cli_flags():
    out = subprocess.check_output(
        [sys.executable, '-B', os.path.join(ROOT, 'code', 'bcq_quant.py'), 'gptq', '--help'],
        text=True,
    )
    for flag in ('--exclude-sinks', '--sink-pos', '--sink-weight', '--cholesky-fp64'):
        assert flag in out, f'missing CLI flag {flag}'
    print('[PASS] CLI flags present on gptq')


if __name__ == '__main__':
    test_build_sink_weights_and_cfg_ids()
    test_hessian_outlier_rejection()
    test_cli_flags()
    print('ALL exclude_sinks TESTS OK')
