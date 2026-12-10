#!/usr/bin/env python3
"""V5-2A step A: put a packed checkpoint's fp16 group scales on the u8 grid, post-hoc, with no re-quantization.

The u8 format stores one fp16 super-scale per row and one u8 per group, decoding scale_g = q_g * s_row. This
applies exactly that grid to an existing pack, so eval6 measures the format change alone, and reports the bytes
and bits-per-weight it reclaims (gu rows are K=2048, down rows K=512, trunk rows K=2048).

  python3 bench/u8scales.py --qdir ~/bcq/work-cal4a/q_alloc_v4a_cal4a-v4 \
      --out ~/bcq/work-cal4a/q_alloc_v4a_cal4a-v4-u8scales
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import bcq_codecs as C  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--qdir', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    old = new = w = 0
    by = {}          # 'experts'/'trunk' -> [old_bytes, new_bytes, weights]
    for name in sorted(os.listdir(a.qdir)):
        if not name.endswith('.pt'):
            continue
        pk = torch.load(f'{a.qdir}/{name}', map_location='cpu')
        for k, v in pk.items():
            if not (isinstance(v, dict) and 'scales' in v):
                continue
            shape, sc = v['meta']['shape'], v['scales']
            rows, K, ng = shape[0] * shape[1], shape[-1], sc.shape[-1]
            assert ng == K // C.G, f'{name}:{k} has {ng} groups for K={K}'
            ob, nb = rows * ng * 2, rows * (ng + 2)       # fp16 per group vs u8 per group + fp16 super-scale
            grp = 'experts' if k.startswith('experts.') else 'trunk'
            b = by.setdefault(grp, [0, 0, 0])
            b[0] += ob
            b[1] += nb
            b[2] += rows * K
            old += ob
            new += nb
            w += rows * K
            v['scales'] = C.u8_scales(sc)                 # dequantized values land exactly on the u8 grid
        torch.save(pk, f'{a.out}/{name}')
    for grp, (ob, nb, ww) in sorted(by.items()):
        if not ww:
            continue
        print(f'  {grp}: {(ob - nb) / 2**20:7.1f} MiB reclaimed, {(ob - nb) * 8 / ww:.4f} bpw of its own weights')
    print(f'{a.out}\n  scales {old / 2**20:.1f} -> {new / 2**20:.1f} MiB, {(old - new) / 2**20:.1f} MiB reclaimed '
          f'= {(old - new) * 8 / w:.4f} bpw over {w / 1e9:.2f}G weights')


if __name__ == '__main__':
    main()
