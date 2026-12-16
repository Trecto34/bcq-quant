#!/usr/bin/env python3
"""Phase-0 profiler: run one bcq_quant.py subcommand under torch.profiler, dump tables.

  profile_phase.py --out DIR [--top N] [--shapes] -- <bcq_quant.py args...>

Writes DIR/{timings.txt,profile_cuda.txt,profile_cpu.txt,groups.txt}. Instrumentation is a monkeypatch
(record_function on QT.forward / C.unrot): no change to the quant math.

record_shapes=True on a whole P4 layer keeps ~24 GB of event metadata (observed: OOM/swap on 32 GB RAM);
use --shapes only for a short window. Timing tables do not need shapes.
"""
import argparse
import os
import sys
import time
import torch
from torch.profiler import profile, ProfilerActivity, record_function

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import bcq_quant as B  # noqa: E402

GROUPS = {
    'QT.forward': ('qt.forward',),
    'unrot': ('unrot',),
    'gemm/matmul': ('gemm', 'addmm', 'matmul', ' bmm', 'mv'),
    'gather/scatter': ('index_select', 'index_add', 'indexing', 'scatter', 'gather', 'embedding'),
    'sort': ('sort',),
    'bincount': ('bincount',),
    'checkpoint recompute': ('recompute',),
    'copies': ('memcpy', 'copy_', 'clone', 'to_copy'),
    'memset/alloc': ('memset', 'empty', 'zeros', 'fill'),
    'elementwise': ('elementwise',),
    'normalization': ('softmax', 'layer_norm', 'rms_norm'),
    'attention/conv': ('attention', 'conv1d', 'delta_rule', 'sdpa'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--shapes', action='store_true', help='record_shapes=True (memory hungry: short windows only)')
    a, rest = ap.parse_known_args()
    if rest and rest[0] == '--':
        rest = rest[1:]
    os.makedirs(a.out, exist_ok=True)

    _qt = B.QT.forward
    def qt_fwd(self, *aa, **kk):
        with record_function('QT.forward'):
            return _qt(self, *aa, **kk)
    B.QT.forward = qt_fwd
    _unrot = B.C.unrot
    def unrot(W, s):
        with record_function('C.unrot'):
            return _unrot(W, s)
    B.C.unrot = unrot

    sys.argv = ['bcq_quant.py'] + rest
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=a.shapes)
    bounded = 'gptq' in rest   # P4 has 1-2M ops per layer: a full-layer trace keeps ~24 GB. Record one argsort->quant window.
    win = {'on': False, 'q': 0, 'done': False}
    if bounded:
        _argsort = torch.argsort
        def argsort(*aa, **kk):
            if not win['on'] and not win['done']:
                prof.start(); win['on'] = True
            return _argsort(*aa, **kk)
        torch.argsort = argsort
        _qt = B.quant_tensor
        def quant_tensor(*aa, **kk):
            r = _qt(*aa, **kk)
            win['q'] += 1
            if win['q'] >= 8 and win['on']:
                torch.cuda.synchronize()
                prof.stop(); win['on'] = False; win['done'] = True
            return r
        B.quant_tensor = quant_tensor
    else:
        prof.start(); win['on'] = True
    B.main()
    if win['on']:
        prof.stop()
    wall = time.time() - t0
    ev = list(prof.key_averages())
    def dt(e):  # torch>=2.15 renamed self_cuda_time_total -> self_device_time_total
        return getattr(e, 'self_device_time_total', 0) or getattr(e, 'self_cuda_time_total', 0)
    cpu = sum(getattr(e, 'self_cpu_time_total', 0) for e in ev)
    cuda = sum(dt(e) for e in ev)
    peak = torch.cuda.max_memory_allocated() / 2**30
    with open(f'{a.out}/timings.txt', 'w') as f:
        f.write(f'wall_s {wall:.1f}\nself_cpu_us {cpu:.0f}\nself_cuda_us {cuda:.0f}\npeak_gpu_gib {peak:.2f}\n')
        f.write(f'cmd {" ".join(rest)}\n')
    with open(f'{a.out}/profile_cuda.txt', 'w') as f:
        f.write(prof.key_averages().table(sort_by='self_device_time_total', row_limit=a.top))
    with open(f'{a.out}/profile_cpu.txt', 'w') as f:
        f.write(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=a.top))
    rows = []
    for g, pats in GROUPS.items():
        c = sum(dt(e) for e in ev if any(p in e.key.lower() for p in pats))
        cp = sum(getattr(e, 'self_cpu_time_total', 0) for e in ev if any(p in e.key.lower() for p in pats))
        rows.append((c, cp, g))
    rows.sort(reverse=True)
    with open(f'{a.out}/groups.txt', 'w') as f:
        f.write(f'{"group":24s} {"cuda_ms":>10s} {"cuda_%":>7s} {"cpu_ms":>10s}\n')
        for c, cp, g in rows:
            f.write(f'{g:24s} {c/1000:10.1f} {100*c/max(cuda,1):6.1f}% {cp/1000:10.1f}\n')
    print(f'wall {wall:.1f}s cpu {cpu/1e6:.1f}s cuda {cuda/1e6:.1f}s peak {peak:.2f} GiB -> {a.out}')


if __name__ == '__main__':
    main()
