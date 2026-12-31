#!/usr/bin/env python3
"""BCQ v4 expert: pack_matrix_xcoal -> decode_matrix_xcoal gives the weights of dequant_spinor_v4_entry (random codes)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import bcq_codecs as C      # noqa: E402
import bcq_decode as D      # noqa: E402
import bcq_pack as P        # noqa: E402
import bcq_spinor as S      # noqa: E402

rng = np.random.default_rng(0)
tables = S.load_spinor_tables('cpu')
for codec, (cb, M64) in tables.items():
    for N, K in ((6, 2048), (5, 512)):               # an odd row count also tests the padding of the scale block
        codes = rng.integers(0, len(cb), (N, K // 2), dtype=np.uint8)
        qb = rng.integers(0, 256, (N, K // 128), dtype=np.uint8)
        srow = rng.uniform(0.01, 0.1, N).astype(np.float16)
        entry = {'codes': torch.tensor(codes)[None], 'u8_bytes': torch.tensor(qb)[None], 's_row': torch.tensor(srow)[None],
                 'codebook': cb.half(), 'M64': M64.half(),
                 'meta': {'codec': codec, 'rotate': True, 'seed': 7, 'shape': [1, N, K], 'format': S.FORMAT}}
        ref = S.dequant_spinor_v4_entry(entry, 'cpu')[0].numpy()
        blob, hi, sc, _ = P.pack_matrix_xcoal(codes, np.zeros((N, K // 128), np.float16), codec, 'u8', (qb, srow))
        f = lambda t: np.asarray(t, dtype=np.float16).astype(np.float32)   # noqa: E731
        got = D.decode_matrix_xcoal(blob, N, K, codec, hi, sc, cb=f(cb), signs=C.signs(K, 7, 'cpu').numpy(), u8=True,
                                    spinor=(f(M64), f(S.SC2_GRID)))
        err = np.abs(got - ref).max()
        assert err < 1e-6, (codec, N, K, err)
print('spinor pack OK')
