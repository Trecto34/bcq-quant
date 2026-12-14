#!/usr/bin/env python3
"""Quantize & pack Qwen4-35B-A3B MTP (mtp.*) into an optional self-contained mtp.safetensors.

Pure NumPy (no PyTorch required; runs fast on BC-250 CPU):
  - Dense trunk (18 matrices): 4 merged HC down/inject stay q8r; 14 other dense matrices use
    --dense-codec (q8r default, or q6r with 13-pt clip search; PreonStar auto-detects by size)
  - Head HC mixer down/up (2 matrices): raw F16 (matches main model output_hc)
  - Norms (9 vectors): raw F32 stored as (1.0 + w) (all Qwen4MoeTextRMSNorm)
  - Routed experts (256 x gate_up + down): WHT-32 rotated + pv2 / pv25 / pv3 using the container's
    fixed Gaussian 2D codebooks + 3-iter LS scale refinement, with fp16 or u8 (V5-2A 0x100) scales,
    XCOAL-packed into blob + expert_table[256, 8].

Also supports --repack-mtp EXISTING_MTP.safetensors (no BF16 source required): converts the 14
non-HC-down dense matrices q8r -> --dense-codec and converts fp16 expert scales -> --expert-scales u8.

Self-contained: writes JSON metadata into safetensors __metadata__["bcq_mtp_meta"].
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
import struct
import sys
import time
import numpy as np
from safetensors.numpy import save_file as save_st_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_pack import (  # noqa: E402
    CODEC_ID,
    align_u32,
    make_signs,
    pack_matrix_xcoal,
    rot_wht32,
    u8_scale_bytes,
    xcoal_groups,
)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def quant_q8r(W):
    """Symmetric group-128 int8 RTN. W [N, K] float32 -> (codes_u8 [N, K], scales_f16 [N, ng])."""
    N, K = W.shape
    ng = K // 128
    v = W.reshape(N, ng, 128)
    s = np.maximum(np.abs(v).max(axis=-1) / 127.0, 1e-10).astype(np.float16)
    sf = s.astype(np.float32)
    q = np.clip(np.round(v / sf[:, :, None]), -127, 127).astype(np.int16)
    codes = (q + 128).astype(np.uint8).reshape(N, K)
    return codes, s


def quant_q6r(W):
    """Symmetric XCOAL group-128 6-bit [-31, 31] with 13-pt clip search (matches bcq_codecs.py)."""
    N, K = W.shape
    ng = K // 128
    grp = xcoal_groups(K, 'q6r')
    ord_k = np.argsort(grp, kind='stable')
    inv_k = np.argsort(ord_k)
    v = W[:, ord_k].reshape(N, ng, 128)
    amax = np.maximum(np.abs(v).max(axis=-1), 1e-12) / 31.0
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_sc = amax.astype(np.float16)
    for f in np.linspace(0.75, 1.05, 13):
        sc16 = np.maximum(amax * float(f), 1e-10).astype(np.float16)
        sf = np.where(sc16 == 0, np.float16(1), sc16).astype(np.float32)[:, :, None]
        q = np.clip(np.round(v / sf), -31, 31) * sf
        err = np.sum((v - q) ** 2, axis=-1)
        better = err < best_err
        best_err[better] = err[better]
        best_sc[better] = sc16[better]
    sf = np.where(best_sc == 0, np.float16(1), best_sc).astype(np.float32)[:, :, None]
    q_int = np.clip(np.round(v / sf), -31, 31).astype(np.int16)
    codes_ord = (q_int + 32).astype(np.uint8).reshape(N, K)
    codes = np.ascontiguousarray(codes_ord[:, inv_k])
    return codes, best_sc


def dequant_q8r(blob_u8, N, K):
    """Dequantize q8r U8 blob -> float32 [N, K]."""
    ng = K // 128
    codes = blob_u8[:N * K].view(np.int8).reshape(N, ng, 128).astype(np.float32)
    sc = blob_u8[N * K:N * K + N * ng * 2].view(np.float16).reshape(N, ng).astype(np.float32)
    return (codes * sc[:, :, None]).reshape(N, K)


def quant_pv_expert(Wr, cb, grp_order, grp_inv, ng, gs):
    """Quantize one rotated expert matrix Wr [R, K] to pv2/pv25/pv3 with 3-iter LS scale refine.
    Returns (codes_u8 [R, K//2], scales_f16 [R, ng])."""
    R, K = Wr.shape
    v = Wr[:, grp_order].reshape(R, ng, gs // 2, 2)  # [R, ng, 64, 2]
    s = np.maximum(np.sqrt(np.mean(v * v, axis=(-2, -1))), 1e-10).astype(np.float32)  # [R, ng]
    cb2 = np.sum(cb * cb, axis=-1)  # [C]
    for _ in range(3):
        t = (v / s[:, :, None, None]).reshape(-1, 2)          # [R*ng*64, 2]
        d = cb2[None, :] - 2.0 * (t @ cb.T)
        idx = np.argmin(d, axis=1).reshape(R, ng, gs // 2)
        q = cb[idx]                                            # [R, ng, 64, 2]
        num = np.sum(v * q, axis=(-2, -1))
        den = np.maximum(np.sum(q * q, axis=(-2, -1)), 1e-20)
        s = np.maximum(num / den, 1e-10)
    s_f16 = s.astype(np.float16)
    sf = s_f16.astype(np.float32)
    t = (v / sf[:, :, None, None]).reshape(-1, 2)
    d = cb2[None, :] - 2.0 * (t @ cb.T)
    idx_grp = np.argmin(d, axis=1).astype(np.uint8).reshape(R, K // 2)
    pair_src = grp_inv[0::2] // 2
    codes = np.ascontiguousarray(idx_grp[:, pair_src])
    return codes, s_f16


def _pack_one_expert(args):
    W_gu, W_dn, s_gu, s_dn, cb_gu, cb_dn, ord_gu, inv_gu, ord_dn, inv_dn, codec, expert_scales = args
    Wr_gu = rot_wht32(W_gu, s_gu)
    c_gu, sc_gu = quant_pv_expert(Wr_gu, cb_gu, ord_gu, inv_gu, 2048 // 128, 128)
    b_gu, hi_gu, sc_off_gu, _ = pack_matrix_xcoal(c_gu, sc_gu, codec, expert_scales)

    Wr_dn = rot_wht32(W_dn, s_dn)
    c_dn, sc_dn = quant_pv_expert(Wr_dn, cb_dn, ord_dn, inv_dn, 512 // 128, 128)
    b_dn, hi_dn, sc_off_dn, _ = pack_matrix_xcoal(c_dn, sc_dn, codec, expert_scales)
    return b_gu, hi_gu, sc_off_gu, b_dn, hi_dn, sc_off_dn


class BF16SafetensorsReader:
    """Zero-torch BF16 safetensors reader via struct + mmap/read."""

    def __init__(self, src_dir):
        self.src_dir = src_dir
        self.wmap = json.load(open(os.path.join(src_dir, 'model.safetensors.index.json')))['weight_map']
        self._hdrs = {}

    def _open_hdr(self, fn):
        if fn not in self._hdrs:
            path = os.path.join(self.src_dir, fn)
            f = open(path, 'rb')
            hlen = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self._hdrs[fn] = (f, 8 + hlen, hdr)
        return self._hdrs[fn]

    def get_f32(self, name):
        fn = self.wmap[name]
        f, base, hdr = self._open_hdr(fn)
        info = hdr[name]
        a, b = info['data_offsets']
        f.seek(base + a)
        raw = f.read(b - a)
        dt = info['dtype']
        shape = info['shape']
        if dt == 'BF16':
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return ((u16.astype(np.uint32) << 16).view(np.float32)).reshape(shape)
        elif dt == 'F32':
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dt == 'F16':
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f'Unsupported dtype {dt} for {name}')


# These 4 HC down/inject tensors are merged into a single q8r tensor by core_bcq.inc and stay q8r.
HC_Q8R_ONLY = {
    'mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.attn_hyper_connection.block_inject_weight.weight',
    'mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight',
}

DENSE_TENSORS = [
    'mtp.fc_embedding.weight',
    'mtp.fc_hidden.weight',
    'mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.attn_hyper_connection.block_inject_weight.weight',
    'mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight',
    'mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight',
    'mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight',
    'mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight',
    'mtp.layers.0.self_attn.q_proj.weight',
    'mtp.layers.0.self_attn.k_proj.weight',
    'mtp.layers.0.self_attn.v_proj.weight',
    'mtp.layers.0.self_attn.o_proj.weight',
    'mtp.layers.0.self_attn.indexer.index_qk_proj.weight',
    'mtp.layers.0.mlp.gate.weight',
    'mtp.layers.0.mlp.shared_expert_gate.weight',
    'mtp.layers.0.mlp.shared_expert.gate_proj.weight',
    'mtp.layers.0.mlp.shared_expert.up_proj.weight',
    'mtp.layers.0.mlp.shared_expert.down_proj.weight',
]

RAW_F16_TENSORS = [
    'mtp.hyper_connection_mixer.input_mix_weight_down.weight',
    'mtp.hyper_connection_mixer.input_mix_weight_up.weight',
]

PLUS1_NORM_TENSORS = [
    'mtp.pre_fc_norm_embedding.weight',
    'mtp.pre_fc_norm_hidden.weight',
    'mtp.hyper_connection_mixer.hc_norm.weight',
    'mtp.layers.0.attn_hyper_connection.hc_norm.weight',
    'mtp.layers.0.mlp_hyper_connection.hc_norm.weight',
    'mtp.layers.0.self_attn.q_norm.weight',
    'mtp.layers.0.self_attn.k_norm.weight',
    'mtp.layers.0.self_attn.indexer.q_layernorm.weight',
    'mtp.layers.0.self_attn.indexer.k_layernorm.weight',
]


def _pack_dense(W, codec):
    if codec == 'q6r':
        codes, scales = quant_q6r(W)
    else:
        codes, scales = quant_q8r(W)
    blob_u32, hi_off, sc_off, lpr = pack_matrix_xcoal(codes, scales, codec)
    return blob_u32.view(np.uint8), hi_off, sc_off, lpr


def repack_existing_mtp(src_mtp, out_path, dense_codec, expert_scales):
    """Repack an existing mtp.safetensors without BF16 source:
    - 14 non-HC-down dense q8r tensors -> dense_codec (q8r or q6r)
    - 256 expert fp16 scales -> expert_scales (fp16 or u8 0x100), preserving exact codes."""
    t0 = time.time()
    with open(src_mtp, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        mtp_meta = json.loads(hdr['__metadata__']['bcq_mtp_meta'])

        def read_raw(k):
            e = hdr[k]
            a, b = e['data_offsets']
            f.seek(base + a)
            dt_map = {'F32': np.float32, 'F16': np.float16, 'U32': np.uint32, 'U8': np.uint8}
            return np.frombuffer(f.read(b - a), dtype=dt_map[e['dtype']]).reshape(e['shape']).copy()

        st_tensors = {}
        for k in hdr:
            if k == '__metadata__':
                continue
            st_tensors[k] = read_raw(k)

    tmeta = mtp_meta['tensors']
    repacked_dense = 0
    for name in DENSE_TENSORS:
        if name in HC_Q8R_ONLY or dense_codec == 'q8r':
            continue
        tm = tmeta[name]
        if tm['codec'] != 'q8r':
            continue
        N, K = tm['shape']
        if K < 128 or (K % 128) != 0:
            continue
        W = dequant_q8r(st_tensors[tm['key']], N, K)
        blob_u8, hi_off, sc_off, lpr = _pack_dense(W, dense_codec)
        st_tensors[tm['key']] = blob_u8
        tmeta[name] = {
            'key': tm['key'], 'codec': dense_codec, 'codec_id': CODEC_ID[dense_codec],
            'rotate': False, 'seed': None, 'signs_key': None,
            'shape': [N, K], 'hi_off_words': hi_off, 'sc_off_words': sc_off,
            'lpr': lpr, 'nbytes': int(blob_u8.nbytes),
        }
        repacked_dense += 1

    # Optionally convert expert fp16 group scales -> u8 (0x100) while preserving exact codes
    if expert_scales == 'u8':
        blob_u32 = st_tensors['blob'].view(np.uint32)
        etable = st_tensors['expert_table'].copy()
        E = etable.shape[0]
        new_blobs = []
        cur_w = 0
        for e in range(E):
            gu_cid_raw, gu_bw, gu_hw, gu_sw = [int(x) for x in etable[e, 0:4]]
            dn_cid_raw, dn_bw, dn_hw, dn_sw = [int(x) for x in etable[e, 4:8]]
            # gate_up [1024, 2048] -> ng=16
            if (gu_cid_raw & 0x100) == 0:
                gu_codes = blob_u32[gu_bw:gu_bw + gu_sw]
                gu_sc = blob_u32[gu_bw + gu_sw:].view(np.float16)[:1024 * 16].reshape(1024, 16)
                raw_sc, _ = u8_scale_bytes(gu_sc, 16)
                b_gu = align_u32(np.concatenate([gu_codes, raw_sc.view(np.uint32)]), 16)
                gu_cid_raw |= 0x100
            else:
                b_gu = blob_u32[gu_bw:dn_bw]
            etable[e, 0] = gu_cid_raw
            etable[e, 1] = cur_w
            etable[e, 2] = gu_hw
            etable[e, 3] = gu_sw
            new_blobs.append(b_gu)
            cur_w += len(b_gu)

            # down [2048, 512] -> ng=4
            nx_bw = int(etable[e + 1, 1]) if e + 1 < E else len(blob_u32)
            if (dn_cid_raw & 0x100) == 0:
                dn_codes = blob_u32[dn_bw:dn_bw + dn_sw]
                dn_sc = blob_u32[dn_bw + dn_sw:].view(np.float16)[:2048 * 4].reshape(2048, 4)
                raw_sc, _ = u8_scale_bytes(dn_sc, 4)
                b_dn = align_u32(np.concatenate([dn_codes, raw_sc.view(np.uint32)]), 16)
                dn_cid_raw |= 0x100
            else:
                b_dn = blob_u32[dn_bw:nx_bw]
            etable[e, 4] = dn_cid_raw
            etable[e, 5] = cur_w
            etable[e, 6] = dn_hw
            etable[e, 7] = dn_sw
            new_blobs.append(b_dn)
            cur_w += len(b_dn)

        exp_u8 = np.concatenate(new_blobs).view(np.uint8)
        st_tensors['blob'] = exp_u8
        st_tensors['expert_table'] = etable
        mtp_meta['blob_bytes'] = int(exp_u8.nbytes)
        mtp_meta['expert_scales'] = 'u8'

    mtp_meta['dense_codec'] = dense_codec
    tmp_path = out_path + '.tmp'
    save_st_numpy(st_tensors, tmp_path, metadata={'bcq_mtp_meta': json.dumps(mtp_meta)})
    os.replace(tmp_path, out_path)
    src_mib = os.path.getsize(src_mtp) / 2**20
    dst_mib = os.path.getsize(out_path) / 2**20
    log(f'REPACK DONE: {src_mtp} ({src_mib:.1f} MiB) -> {out_path} ({dst_mib:.1f} MiB, '
        f'-{src_mib - dst_mib:.1f} MiB; {repacked_dense} dense->{dense_codec}, expert_scales={expert_scales}) in {time.time() - t0:.1f}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', help='HF BF16 source directory (shards 31,32,33 + index)')
    ap.add_argument('--repack-mtp', help='Existing mtp.safetensors to repack without BF16 source')
    ap.add_argument('--model-dir', help='Target BCQ model directory (reads codebooks from bcq.json, writes mtp.safetensors)')
    ap.add_argument('--dense-codec', choices=('q8r', 'q6r'), default='q8r',
                    help='Codec for the 14 non-HC-down MTP dense matrices (default q8r; q6r saves ~11.4 MiB)')
    ap.add_argument('--expert-codec', choices=('pv2', 'pv25', 'pv3'), default='pv2',
                    help='Expert codec for BF16 packing (default pv2)')
    ap.add_argument('--expert-scales', choices=('fp16', 'u8'), default='fp16',
                    help='Expert group scales: fp16 (default) or u8 (V5-2A 0x100, saves ~4.7 MiB)')
    ap.add_argument('--out', default=None, help='Output path (default <model-dir>/mtp.safetensors)')
    a = ap.parse_args()

    if a.repack_mtp:
        out_path = a.out or (os.path.join(a.model_dir, 'mtp.safetensors') if a.model_dir else None)
        if not out_path:
            raise SystemExit('--repack-mtp requires --out or --model-dir')
        return repack_existing_mtp(a.repack_mtp, out_path, a.dense_codec, a.expert_scales)

    if not a.src or not a.model_dir:
        raise SystemExit('--src and --model-dir are required (unless --repack-mtp is used)')

    t0 = time.time()
    out_path = a.out or os.path.join(a.model_dir, 'mtp.safetensors')
    bcq_meta = json.load(open(os.path.join(a.model_dir, 'bcq.json')))
    cb_gu = np.array(bcq_meta['codebooks'][f'cb_gate_up_{a.expert_codec}'], dtype=np.float16).astype(np.float32)
    cb_dn = np.array(bcq_meta['codebooks'][f'cb_down_{a.expert_codec}'], dtype=np.float16).astype(np.float32)

    reader = BF16SafetensorsReader(a.src)
    st_tensors = {}
    tmeta = {}
    dense_bytes = 0

    log('Packing 9 MTP norms (F32, 1.0 + w)...')
    for name in PLUS1_NORM_TENSORS:
        arr = (reader.get_f32(name) + 1.0).astype(np.float32)
        key = name.replace('.', '__')
        st_tensors[key] = arr
        tmeta[name] = {'key': key, 'codec': 'raw', 'dtype': 'F32', 'shape': list(arr.shape), 'norm_plus1': True, 'nbytes': int(arr.nbytes)}
        dense_bytes += arr.nbytes

    log('Packing 2 MTP head HC mixer weights (raw F16)...')
    for name in RAW_F16_TENSORS:
        arr = reader.get_f32(name).astype(np.float16)
        key = name.replace('.', '__')
        st_tensors[key] = arr
        tmeta[name] = {'key': key, 'codec': 'raw', 'dtype': 'F16', 'shape': list(arr.shape), 'norm_plus1': False, 'nbytes': int(arr.nbytes)}
        dense_bytes += arr.nbytes

    log(f'Quantizing 18 MTP dense matrices (non-HC-down={a.dense_codec}, HC-down=q8r)...')
    for name in DENSE_TENSORS:
        W = reader.get_f32(name)
        codec = 'q8r' if name in HC_Q8R_ONLY else a.dense_codec
        blob_u8, hi_off, sc_off, lpr = _pack_dense(W, codec)
        key = name.replace('.', '__')
        st_tensors[key] = blob_u8
        tmeta[name] = {
            'key': key, 'codec': codec, 'codec_id': CODEC_ID[codec],
            'rotate': False, 'seed': None, 'signs_key': None,
            'shape': list(W.shape), 'hi_off_words': hi_off, 'sc_off_words': sc_off,
            'lpr': lpr, 'nbytes': int(blob_u8.nbytes),
        }
        dense_bytes += blob_u8.nbytes
    log(f'  MTP trunk packed: {dense_bytes / 2**20:.2f} MiB ({time.time() - t0:.1f}s)')

    # Routed experts: 256 x (gate_up [1024, 2048] + down [2048, 512])
    seed_gu, seed_dn = 401001, 401002
    s_gu, w_gu = make_signs(2048, seed_gu)
    s_dn, w_dn = make_signs(512, seed_dn)
    sk_gu = f'signs__{seed_gu}__2048'
    sk_dn = f'signs__{seed_dn}__512'
    st_tensors[sk_gu] = w_gu
    st_tensors[sk_dn] = w_dn

    grp_gu = xcoal_groups(2048, a.expert_codec)
    ord_gu = np.argsort(grp_gu, kind='stable')
    inv_gu = np.argsort(ord_gu)
    assert np.all(ord_gu[1::2] - ord_gu[0::2] == 1)

    grp_dn = xcoal_groups(512, a.expert_codec)
    ord_dn = np.argsort(grp_dn, kind='stable')
    inv_dn = np.argsort(ord_dn)
    assert np.all(ord_dn[1::2] - ord_dn[0::2] == 1)

    log(f'Loading MTP experts BF16 and quantizing 256 experts to {a.expert_codec} ({a.expert_scales} scales, WHT-32 + 3-iter LS)...')
    W_gu_all = reader.get_f32('mtp.layers.0.mlp.experts.gate_up_proj')  # [256, 1024, 2048]
    W_dn_all = reader.get_f32('mtp.layers.0.mlp.experts.down_proj')     # [256, 2048, 512]
    E = W_gu_all.shape[0]
    assert E == 256 and W_gu_all.shape == (256, 1024, 2048) and W_dn_all.shape == (256, 2048, 512)

    blobs = []
    cur_words = 0
    etable = np.zeros((E, 8), dtype=np.uint32)
    cid = CODEC_ID[a.expert_codec] | (0x100 if a.expert_scales == 'u8' else 0)
    t_exp = time.time()
    n_workers = max(1, min(os.cpu_count() or 1, 8))
    log(f'  using {n_workers} CPU workers for {E} experts...')
    tasks = [
        (W_gu_all[e], W_dn_all[e], s_gu, s_dn, cb_gu, cb_dn, ord_gu, inv_gu, ord_dn, inv_dn, a.expert_codec, a.expert_scales)
        for e in range(E)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for e, (b_gu, hi_gu, sc_off_gu, b_dn, hi_dn, sc_off_dn) in enumerate(pool.map(_pack_one_expert, tasks, chunksize=4)):
            etable[e, 0] = cid
            etable[e, 1] = cur_words
            etable[e, 2] = hi_gu
            etable[e, 3] = sc_off_gu
            blobs.append(b_gu)
            cur_words += len(b_gu)

            etable[e, 4] = cid
            etable[e, 5] = cur_words
            etable[e, 6] = hi_dn
            etable[e, 7] = sc_off_dn
            blobs.append(b_dn)
            cur_words += len(b_dn)

            if (e + 1) % 64 == 0:
                log(f'  experts {e + 1}/{E} ({time.time() - t_exp:.1f}s)')

    del W_gu_all, W_dn_all
    exp_blob_u8 = np.concatenate(blobs).view(np.uint8)
    st_tensors['blob'] = exp_blob_u8
    st_tensors['expert_table'] = etable

    mtp_meta = {
        'format_version': 1,
        'arch': 'qwen4_moe_mtp',
        'dense_codec': a.dense_codec,
        'expert_codec': a.expert_codec,
        'expert_scales': a.expert_scales,
        'gate_up': {'rotate': True, 'seed': seed_gu, 'signs_key': sk_gu, 'shape': [1024, 2048]},
        'down': {'rotate': True, 'seed': seed_dn, 'signs_key': sk_dn, 'shape': [2048, 512]},
        'blob_bytes': int(exp_blob_u8.nbytes),
        'tensors': tmeta,
    }

    tmp_path = out_path + '.tmp'
    save_st_numpy(st_tensors, tmp_path, metadata={'bcq_mtp_meta': json.dumps(mtp_meta)})
    os.replace(tmp_path, out_path)
    total_mib = os.path.getsize(out_path) / 2**20
    log(f'DONE! Wrote {out_path}: {total_mib:.1f} MiB '
        f'(trunk {dense_bytes/2**20:.1f} MiB + experts {exp_blob_u8.nbytes/2**20:.1f} MiB) in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
