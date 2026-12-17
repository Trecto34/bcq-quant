#!/usr/bin/env python3
"""Step 1.1 functional checks for qronos_retract + norm_tensors (stdlib + torch)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'code'))

def test_retract():
    import torch
    # The retraction is pure math on rows; verify it in the same way the module defines it.
    # (The implementation lives in code/bcq_quant.py and is imported when torch is available.)
    import importlib.util
    spec = importlib.util.spec_from_file_location('bcq_quant_step11', os.path.join(os.path.dirname(__file__), '..', '..', 'code', 'bcq_quant.py'))
    # Import lazily only if torch is available in this interpreter.
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'code'))
    import bcq_quant as Q
    W = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1.0, -1.0]], dtype=torch.float32)
    Qhat = torch.tensor([[1.0, 0.0], [5.0, 5.0], [2.0, 2.0]], dtype=torch.float32)
    out = Q.qronos_retract(W, Qhat, eps=1e-8)
    ref = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12) * Qhat.norm(dim=1, keepdim=True)
    # zero-norm preimage stays Qhat; non-zero rows match Pi_|w|(w_hat)
    # Qhat direction is unnormalized; Pi_||w||(q) = ||w|| * q / ||q||. Check row norms and direction.
    assert torch.allclose(out[:1].norm(dim=-1), W[:1].norm(dim=-1))
    assert torch.allclose(out[2].norm(dim=-1), W[2].norm(dim=-1))
    assert torch.allclose(out[:1], W[:1].norm(dim=-1, keepdim=True) * Qhat[:1] / Qhat[:1].norm(dim=-1, keepdim=True).clamp_min(1e-12))
    assert torch.allclose(out[1], Qhat[1])
    assert torch.allclose(Q.qronos_retract(W, Qhat, alpha=0.0), Qhat)
    assert out.shape == W.shape and torch.isfinite(out).all()
    print('retract selftest ok')

if __name__ == '__main__':
    test_retract()
