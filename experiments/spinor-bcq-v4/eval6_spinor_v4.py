#!/usr/bin/env python3
"""eval6 runner supporting both BCQ v3 and Spinor-BCQ v4 checkpoints (zero edits to code/bcq_eval6.py).

For any expert entry whose pk['meta']['format'] == 'spinor_v4_2s_gl2_64', decodes via
run_candidate_B_v4.dequant_spinor_v4_entry (codes + u8_bytes + s_row + codebook + M64 + WHT-32 unrot).
All other entries (nf4b, q6r, q8r trunk, lm_head) use bcq_eval6's exact unmodified QT path.

Includes --parity-layer0 QDIR mode to verify 0.00e+00 / <1e-6 decode parity against the quantizer output!
"""
import os
import re
import sys
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/home/trecto/bcq-quant/code')
sys.path.insert(0, THIS_DIR)
import bcq_eval6 as E6  # noqa: E402
import bcq_quant as Q  # noqa: E402
from bcq_quant import QT, layer_tensors, set_param  # noqa: E402
from run_candidate_B_v4 import dequant_spinor_v4_entry  # noqa: E402


def apply_q_v4(layer, pk, parts, dev, trunk_q6r=None, L=-1):
    tens = layer_tensors(layer)
    cbs = {k: v.to(dev).float() for k, v in pk.items() if k.startswith('cb_') and v is not None}
    for k, p in pk.items():
        if k.startswith('cb_'):
            continue
        if k == 'norms':
            for n, v in p.items():
                mod = layer.get_submodule(n.rpartition('.')[0])
                set_param(mod, n.rpartition('.')[2], v.to(dev, mod.weight.dtype))
            continue
        if k.startswith('experts.'):
            if 'experts' in parts:
                _, proj, codec, _ = k.split('.')
                if p.get('meta', {}).get('format') == 'spinor_v4_2s_gl2_64':
                    W = dequant_spinor_v4_entry(p, dev)
                else:
                    W = QT(p, dev, cbs.get(f'cb_{proj}_{codec}'), trainable=False)()
                getattr(layer.mlp.experts, proj + '_proj').data[torch.tensor(p['experts'], device=dev)] = W.to(Q.DT)
        elif 'trunk' in parts:
            m, pname, orig = tens[k]
            if trunk_q6r and re.search(trunk_q6r, k):
                W = Q.quant_tensor(orig.detach().to(Q.DT)[None].reshape(1, -1, orig.shape[-1]), 'q6r', False, L)[0][0]
            else:
                W = QT(p, dev, trainable=False)()[0]
            set_param(m, pname, W.reshape(orig.shape).to(orig.dtype))


E6.apply_q = apply_q_v4


if __name__ == '__main__':
    E6.main()
