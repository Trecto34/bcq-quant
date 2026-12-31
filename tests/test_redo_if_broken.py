"""python tests/test_redo_if_broken.py (CPU, no model)"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import bcq_spinor as S
W = torch.randn(3, 8, 64); W[2] = 0   # expert 2 is a pruned (all-zero) expert


def fake(faults):
    n = [0]

    def q(W3, codec, H=None):
        n[0] += 1; out = W3 * 1.1
        if n[0] <= len(faults): out[1, 0, 5] = faults[n[0] - 1]
        return out, n[0]
    return S.redo_if_broken(q)


assert fake([])(W, 'nf4b')[1] == 1                                # healthy: one call, same result
out, n = fake([1e4, float('nan')])(W, 'nf4b', H=None); assert n == 3 and torch.equal(out, W * 1.1)
try: fake([1e4] * 3)(W, 'nf4b')
except RuntimeError: pass
else: raise SystemExit('a broken result was accepted')
print('test_redo_if_broken OK')
