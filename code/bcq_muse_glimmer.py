#!/usr/bin/env python3
"""bcq_muse_glimmer: layer-major BCQ quantizer & packer for meta-models/Muse-Glimmer-1.5-30B.

Designed for:
  - Single-BC-250 fit (~11.0-11.8 GiB resident GPU weights, leaving headroom for 64K-128K SealKV + optional DFlash-2)
  - Clean multi-node distributed inference (p36-stage across multiple BC-250s or RTX 3080 + BC-250) via
    self-contained per-layer files `layers/layer_00..51.safetensors`.

Architecture specifics (verified against transformers.models.muse_glimmer.modeling_muse_glimmer):
  - Dense 52 layers: 3x SWA-2048 (RoPE theta=500k) + 1x global NoPE (layer_rope_theta == 0)
  - GQA 32 Q / 2 KV (head_dim=128), weight-less QK-RMSNorm + Q *= qk_scale_factor (3.87),
    sigmoid output gate (`attn_out * sigmoid(gate_proj(x))` before `o_proj`)
  - 4 CenteredRMSNorms per layer (`(1 + w)`, eps=1e-5 pre / 1e-8 post); final `norm` is plain RMSNorm (`w`, eps=1e-5)
  - Weight-less RMSNorm applied on top of raw BF16 embed_tokens (kept raw for DFlash compatibility)
  - Logits: `T * tanh(lm_head(norm(h)) * output_multiplier / T)` with T=20.0, output_multiplier=0.19611613513818404
  - All linear input dims (6656, 4096, 19968) are multiples of 128 -> exact WHT-32 + XCOAL group-128 support.

Commands:
  corpus   re-tokenize cal4a corpus.pt with Muse-Glimmer tokenizer
  stats    P1 teacher pass (1 layer on GPU at a time, FP32) -> per-projection E[x^2], importance, ref_top64
  sense    P2 empirical per-class / per-layer-group KLD sensitivity probe on eval subset
  alloc    P3 knapsack over 52 x 8 = 416 dense matrices (pv3 / nf4b / q6r / q8r) for exact target GPU GiB
  gptq     P4 sequential student-propagated WHT-32 + GPTQ (shared Hessians, row-chunked VRAM-safe, CPU FP64 Cholesky)
  pack     P6 pack BCQ v1 container (arch: muse_glimmer) with per-layer safetensors + FlashHead / bucketed lm_head
"""
import argparse
import gc
import heapq
import json
import math
import os
import shutil
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as save_st_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcq_codecs as C  # noqa: E402
import bcq_pack as P    # noqa: E402
import bcq_pack_flashhead as FH  # noqa: E402

DT = getattr(torch, os.environ.get('BCQ_DTYPE', 'float32'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Relative MSE per codec (WHT-32 rotated, scale group 128; q8r unrotated).
# Matches bcq_inkling2.py & BCQ P0.3 / codec_sweep measurements.
CODEC_ERR = {
    'pv2':  0.1040,
    'pv25': 0.0540,
    'pv3':  0.0260,
    'nf4b': 0.0073,
    'q6r':  0.00048,
    'q8r':  0.00003,
}

# Projection groups sharing the same input activation & Hessian per layer.
# (proj_name, input_group, class_name)
LAYER_PROJS = (
    ('self_attn.q_proj',    'attn_in',   'attn_q'),
    ('self_attn.k_proj',    'attn_in',   'attn_kv'),
    ('self_attn.v_proj',    'attn_in',   'attn_kv'),
    ('self_attn.gate_proj', 'attn_in',   'attn_gate'),
    ('self_attn.o_proj',    'o_proj',    'attn_o'),
    ('mlp.gate_proj',       'mlp_in',    'mlp_gate'),
    ('mlp.up_proj',         'mlp_in',    'mlp_up'),
    ('mlp.down_proj',       'down_proj', 'mlp_down'),
)

CENTERED_NORM_NAMES = (
    'input_layernorm',
    'post_attention_layernorm',
    'pre_feedforward_layernorm',
    'post_feedforward_layernorm',
)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def proj_seed(layer_idx, group_name, K):
    """Deterministic WHT-32 sign seed shared across projections that read the same input vector."""
    return zlib.crc32(f'bcq-mg-{layer_idx}-{group_name}-{K}'.encode())


def torch_sign_words(K, seed):
    """Pack C.signs(K, seed) +/-1 vector into uint32[K/32] bitmask matching bcq_wht32.comp."""
    g = torch.Generator().manual_seed(int(seed))
    bits = torch.randint(0, 2, (K,), generator=g).numpy().astype(np.uint32)
    return np.bitwise_or.reduce(
        bits.reshape(K // 32, 32) << np.arange(32, dtype=np.uint32)[None, :], axis=1
    ).astype(np.uint32)


def rot_hessian_lowmem(H_cpu, s_gpu, chunk=2048):
    """Compute H' = R^T H R for R = diag(s) blockdiag(H32) without holding 3 full [K,K] GPU copies.
    H_cpu: [K, K] float32 (CPU or GPU). Returns rotated [K, K] float32 on GPU.
    """
    K = H_cpu.shape[0]
    H32 = C._h32(s_gpu.device)
    dev = s_gpu.device
    # Pass 1: rotate columns (last dim) row-by-row into a single GPU matrix
    H_out = torch.empty((K, K), dtype=torch.float32, device=dev)
    for r0 in range(0, K, chunk):
        r1 = min(r0 + chunk, K)
        blk = H_cpu[r0:r1].to(dev, torch.float32)
        H_out[r0:r1] = ((blk * s_gpu).reshape(r1 - r0, K // 32, 32) @ H32).reshape(r1 - r0, K)
        del blk
    # Pass 2: rotate rows (first dim) in-place by column chunks
    for c0 in range(0, K, chunk):
        c1 = min(c0 + chunk, K)
        blk = H_out[:, c0:c1].T.contiguous()  # [c, K]
        blk = ((blk * s_gpu).reshape(c1 - c0, K // 32, 32) @ H32).reshape(c1 - c0, K)
        H_out[:, c0:c1] = blk.T
        del blk
    return H_out


def rot_rows_lowmem(W_cpu, s_gpu, chunk=2048):
    """Rotate W [R, K] along K in VRAM-safe row chunks; returns float32 on CPU."""
    R, K = W_cpu.shape
    out = torch.empty((R, K), dtype=torch.float32)
    for r0 in range(0, R, chunk):
        r1 = min(r0 + chunk, R)
        blk = W_cpu[r0:r1].to(s_gpu.device, torch.float32)
        out[r0:r1] = C.rot(blk, s_gpu).cpu()
        del blk
    return out


def unrot_rows_lowmem(Wr_cpu, s_gpu, chunk=2048):
    """Unrotate Wr [R, K] along K in VRAM-safe row chunks; returns float32 on CPU."""
    R, K = Wr_cpu.shape
    out = torch.empty((R, K), dtype=torch.float32)
    for r0 in range(0, R, chunk):
        r1 = min(r0 + chunk, R)
        blk = Wr_cpu[r0:r1].to(s_gpu.device, torch.float32)
        out[r0:r1] = C.unrot(blk, s_gpu).cpu()
        del blk
    return out


def prepare_gptq_U(H_in, seed, rotate, damp=0.08, cholesky_fp64=False, cholesky_fp64_device='cpu', dev='cuda'):
    """Rotate Hessian (if rotate=True) and compute upper Cholesky inverse factor U [K, K] ONCE.
    H_in may be on GPU or CPU. If cholesky_fp64=False, uses fast GPU FP32 reverse Cholesky with
    automatic CPU FP64 fallback if any minor is non-PD.
    Returns (U_gpu [K, K] fp32, diag_gpu [K] fp32, dead_gpu [K] bool, s_gpu or None).
    """
    K = H_in.shape[0]
    s_gpu = C.signs(K, seed, dev) if rotate else None
    if rotate:
        H_dev = rot_hessian_lowmem(H_in, s_gpu)
    else:
        H_dev = H_in.to(dev, torch.float32).clone()

    diag = torch.diagonal(H_dev, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    diag_out = diag.clone()
    if cholesky_fp64:
        lam = torch.tensor([float(damp) * float(diag_out.double().mean().item())], device=dev, dtype=torch.float64)
        U = C.cholesky_upper_inv(
            H_dev.unsqueeze(0), lam, fp64=True, fp64_device=cholesky_fp64_device
        )[0]
    else:
        lam = torch.tensor([float(damp) * float(diag_out.mean().item())], device=dev, dtype=torch.float32)
        try:
            # Fast single-pass GPU FP32 reverse Cholesky (avoids 3-pass cholesky_inverse memory spike)
            Hrev = (0.5 * (H_dev + H_dev.T)).flip(-2, -1)
            del H_dev
            H_dev = None
            Hrev.diagonal().add_(float(lam.item()))
            Lrev, info = torch.linalg.cholesky_ex(Hrev)
            if int(info.item()) != 0:
                raise RuntimeError(f'non-PD info={int(info.item())}')
            del Hrev
            eye = torch.eye(K, dtype=torch.float32, device=dev)
            Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
            del Lrev, eye
            U = Urev.flip(-2, -1).contiguous()
            del Urev
        except Exception as e:
            log(f'  FP32 GPU Cholesky fallback -> CPU FP64 ({e})')
            torch.cuda.empty_cache()
            H_fb = rot_hessian_lowmem(H_in, s_gpu) if rotate else H_in.to(dev, torch.float32).clone()
            torch.diagonal(H_fb, dim1=-2, dim2=-1)[dead] = 1.0
            lam64 = torch.tensor([float(damp) * float(diag_out.double().mean().item())], device=dev, dtype=torch.float64)
            U = C.cholesky_upper_inv(
                H_fb.unsqueeze(0), lam64, fp64=True, fp64_device=cholesky_fp64_device
            )[0]
            del H_fb
    if H_dev is not None:
        del H_dev
    torch.cuda.empty_cache()
    return U, diag_out, dead, s_gpu


@torch.no_grad()
def gptq_dense_with_U(W_cpu, U_gpu, diag_gpu, dead_gpu, s_gpu, codec, rotate,
                      scales_mode='fp16', row_chunk=20480, scale_chunk=512, block=128):
    """VRAM-safe dense GPTQ reusing precomputed U_gpu [K, K].
    Chunks ONLY group_scales (scale_chunk=512 so pv3 cdist stays <1.3 GiB) while running the GPTQ
    column loop across large row_chunk (default 20480 = 1 single pass per Muse-Glimmer matrix -> ~20x faster!).
    Mathematically bit-exact vs running bcq_codecs.gptq on the full [1, R, K] matrix.

    Returns (What_cpu [R, K] fp32, codes_cpu [R, K or K/2] uint8, scales_cpu [R, ng] fp16).
    """
    dev = U_gpu.device
    R, K = W_cpu.shape
    grp = C.xcoal_groups(K, codec).to(dev)
    ng = int(grp.max().item()) + 1
    pair = codec in C.PV_K
    cb = C.gauss_codebook(C.PV_K[codec], dev) if pair else None
    nf4_mid = (C.NF4.to(dev)[1:] + C.NF4.to(dev)[:-1]) / 2 if codec == 'nf4b' else None

    What_cpu = torch.empty((R, K), dtype=torch.float32)
    codes_cpu = torch.empty((R, K // 2 if pair else K), dtype=torch.uint8)
    scales_cpu = torch.empty((R, ng), dtype=torch.float16)

    U = U_gpu.unsqueeze(0)  # [1, K, K]
    d_in = diag_gpu.unsqueeze(0)  # [1, K]

    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        Wc = W_cpu[r0:r1].to(dev, torch.float32)
        if rotate:
            W = C.rot(Wc, s_gpu).unsqueeze(0)
        else:
            W = Wc.unsqueeze(0).clone()
        del Wc
        W[:, :, dead_gpu] = 0.0

        # Compute group scales in small scale_chunk slices so pv3 64-entry cdist never OOMs
        nr = r1 - r0
        s = torch.empty((1, nr, ng), dtype=torch.float32, device=dev)
        for s0 in range(0, nr, scale_chunk):
            s1 = min(s0 + scale_chunk, nr)
            sc_blk = C.group_scales(W[:, s0:s1, :], codec, grp, d_in.clone(), cb=cb)
            if scales_mode == 'u8':
                sc_blk = C.u8_scales(sc_blk)
            s[:, s0:s1, :] = sc_blk
            del sc_blk
        Q = torch.zeros_like(W)
        codes = torch.zeros(1, nr, K // 2 if pair else K, dtype=torch.uint8, device=dev)

        for i1 in range(0, K, block):
            i2 = min(i1 + block, K)
            W1 = W[:, :, i1:i2].clone()
            U1 = U[:, i1:i2, i1:i2]
            Err = torch.zeros_like(W1)
            j = 0
            while j < i2 - i1:
                k = i1 + j
                sc = s[:, :, grp[k]]
                if pair:
                    q2, idx = C.q_pair(W1[:, :, j:j + 2], sc, cb)
                    codes[:, :, k // 2] = idx.to(torch.uint8)
                    for c_i in range(2):
                        jj = j + c_i
                        e = (W1[:, :, jj] - q2[:, :, c_i]) / U1[:, jj, jj][:, None]
                        W1[:, :, jj:] -= e[:, :, None] * U1[:, jj, jj:][:, None, :]
                        Q[:, :, i1 + jj] = q2[:, :, c_i]
                        Err[:, :, jj] = e
                    j += 2
                else:
                    q = C.q_col(W1[:, :, j], sc, codec)
                    if codec == 'q8r':
                        codes[:, :, k] = (torch.round(q / sc) + 128).clamp(0, 255).to(torch.uint8)
                    elif codec == 'q6r':
                        codes[:, :, k] = (torch.round(q / sc) + 32).clamp(1, 63).to(torch.uint8)
                    else:
                        codes[:, :, k] = torch.bucketize((q / sc).contiguous(), nf4_mid).to(torch.uint8)
                    e = (W1[:, :, j] - q) / U1[:, j, j][:, None]
                    W1[:, :, j:] -= e[:, :, None] * U1[:, j, j:][:, None, :]
                    Q[:, :, k] = q
                    Err[:, :, j] = e
                    j += 1
            W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]

        Wu = C.unrot(Q[0], s_gpu) if rotate else Q[0]
        What_cpu[r0:r1] = Wu.cpu()
        codes_cpu[r0:r1] = codes[0].cpu()
        scales_cpu[r0:r1] = s[0].half().cpu()
        del W, Q, codes, s, Wu
    return What_cpu, codes_cpu, scales_cpu


@torch.no_grad()
def rtn_dense_chunked(W_cpu, codec, rotate=False, seed=0, scales_mode='fp16', row_chunk=512, dev='cuda'):
    """Row-chunked RTN (VRAM-safe for large dense matrices, including pv3)."""
    R, K = W_cpu.shape
    grp = C.xcoal_groups(K, codec).to(dev)
    ng = int(grp.max().item()) + 1
    pair = codec in C.PV_K
    cb = C.gauss_codebook(C.PV_K[codec], dev) if pair else None
    s_gpu = C.signs(K, seed, dev) if rotate else None

    What_cpu = torch.empty((R, K), dtype=torch.float32)
    codes_cpu = torch.empty((R, K // 2 if pair else K), dtype=torch.uint8)
    scales_cpu = torch.empty((R, ng), dtype=torch.float16)

    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        Wc = W_cpu[r0:r1].to(dev, torch.float32)
        Wr = C.rot(Wc, s_gpu) if rotate else Wc
        Q, cd, sc = C.rtn(Wr.unsqueeze(0), codec, grp, cb=cb)
        if scales_mode == 'u8':
            sc_eff = C.u8_scales(sc)
            # Re-quantize against u8 scales for exact parity
            sk = sc_eff[:, :, grp]
            if pair:
                Q = cb[cd.long()].reshape(1, r1 - r0, K) * sk
            elif codec == 'q8r':
                Q = (cd.float() - 128.0) * sk
            elif codec == 'q6r':
                Q = (cd.float() - 32.0) * sk
            else:
                Q = C.NF4.to(dev)[cd.long()] * sk
            sc = sc_eff.half()
        Wu = C.unrot(Q[0], s_gpu) if rotate else Q[0]
        What_cpu[r0:r1] = Wu.cpu()
        codes_cpu[r0:r1] = cd[0].cpu()
        scales_cpu[r0:r1] = sc[0].cpu()
        del Wc, Wr, Q, cd, sc, Wu
    return What_cpu, codes_cpu, scales_cpu


@torch.no_grad()
def dequant_dense_record(rec, dev='cuda', row_chunk=2048):
    """Reconstruct float32 [R, K] weight from a saved quantized projection dict."""
    codec = rec['codec']
    rotate = bool(rec['rotate'])
    scales_mode = rec.get('scales_mode', 'fp16')
    codes = rec['codes']
    scales = rec['scales']
    R = codes.shape[0]
    pair = codec in C.PV_K
    K = codes.shape[1] * (2 if pair else 1)
    grp = C.xcoal_groups(K, codec).to(dev)
    cb = C.gauss_codebook(C.PV_K[codec], dev) if pair else None
    s_gpu = C.signs(K, rec['seed'], dev) if rotate else None
    nf4 = C.NF4.to(dev) if codec == 'nf4b' else None

    out = torch.empty((R, K), dtype=DT)
    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        cd = codes[r0:r1].to(dev)
        sc = scales[r0:r1].to(dev, torch.float32)
        if scales_mode == 'u8':
            sc = C.u8_scales(sc.unsqueeze(0))[0]
        sk = sc[:, grp]
        if pair:
            Wr = cb[cd.long()].reshape(r1 - r0, K) * sk
        elif codec == 'q6r':
            Wr = (cd.float() - 32.0) * sk
        elif codec == 'nf4b':
            Wr = nf4[cd.long()] * sk
        else:
            Wr = (cd.float() - 128.0) * sk
        Wu = C.unrot(Wr, s_gpu) if rotate else Wr
        out[r0:r1] = Wu.to(DT).cpu()
        del cd, sc, sk, Wr, Wu
    return out


# ======================================================================================
# Layer-major HF MuseGlimmerTextModel wrapper (1 layer on GPU at a time)
# ======================================================================================

class MuseGlimmerLM:
    """Layer-major Muse-Glimmer-1.5 text model loader (1 physical decoder layer on GPU at a time)."""

    def __init__(self, src, dev='cuda', attn_impl='sdpa'):
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        from transformers.models.muse_glimmer import modeling_muse_glimmer as M

        self.M = M
        self.src = src
        self.dev = dev
        cfg = AutoConfig.from_pretrained(src)
        self.full_cfg = cfg
        self.cfg = getattr(cfg, 'text_config', cfg)
        self.cfg._attn_implementation = attn_impl

        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            self.model = M.MuseGlimmerTextModel(self.cfg)
        torch.set_default_dtype(torch.float32)

        idx_path = os.path.join(src, 'model.safetensors.index.json')
        if os.path.isfile(idx_path):
            self.wmap = json.load(open(idx_path))['weight_map']
        else:
            st_file = 'model.safetensors'
            with safe_open(os.path.join(src, st_file), 'pt', device='cpu') as f:
                self.wmap = {k: st_file for k in f.keys()}
        self.files = {}

        self.pfx = 'model.language_model.' if 'model.language_model.embed_tokens.weight' in self.wmap else 'model.'
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.hidden_size = int(self.cfg.hidden_size)
        self.inter_size = int(self.cfg.intermediate_size)
        self.vocab_size = int(self.cfg.vocab_size)
        self.head_dim = int(self.cfg.head_dim)
        self.n_q_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.q_dim = self.n_q_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.output_multiplier = float(getattr(self.cfg, 'output_multiplier', 1.0) or 1.0)
        self.softcap = float(getattr(self.cfg, 'final_logit_softcapping', 0.0) or 0.0)

        # Resident small global tensors: embed on CPU (BF16), final norm + RoPE inv_freq on GPU (DT)
        self.embed_w = self.get(self.pfx + 'embed_tokens.weight', 'cpu')
        self.model.norm._parameters['weight'] = nn.Parameter(
            self.get(self.pfx + 'norm.weight', dev).to(DT), requires_grad=False
        )
        # Re-init rotary_emb buffers cleanly on GPU
        inv_freq, attn_scale = M.MuseGlimmerTextRotaryEmbedding.compute_default_rope_parameters(self.cfg)
        self.model.rotary_emb.inv_freq = inv_freq.to(dev)
        self.model.rotary_emb.original_inv_freq = inv_freq.clone().to(dev)
        self.model.rotary_emb.attention_scaling = attn_scale
        self._lm_head = None

    def _sf(self, name):
        f = self.wmap[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.src, f), 'pt', device='cpu')
        return self.files[f]

    def get(self, name, device='cpu'):
        return self._sf(name).get_tensor(name).to(device)

    def head_cpu(self):
        k = 'lm_head.weight' if 'lm_head.weight' in self.wmap else (self.pfx + 'embed_tokens.weight')
        return self.get(k, 'cpu')

    def head_gpu(self):
        if self._lm_head is None:
            self._lm_head = self.head_cpu().to(self.dev, DT)
        return self._lm_head

    def free_head_gpu(self):
        self._lm_head = None
        torch.cuda.empty_cache()

    def layer_raw_tensors(self, i):
        """Return dict {submodule_param: cpu_tensor} for decoder layer i."""
        p = f'{self.pfx}layers.{i}.'
        out = {}
        for proj, _, _ in LAYER_PROJS:
            out[f'{proj}.weight'] = self.get(f'{p}{proj}.weight', 'cpu')
        for nm in CENTERED_NORM_NAMES:
            out[f'{nm}.weight'] = self.get(f'{p}{nm}.weight', 'cpu')
        return out

    def load_layer(self, i, overrides=None):
        """Materialize decoder layer i onto GPU (DT), applying optional overrides dict."""
        layer = self.model.layers[i]
        tensors = self.layer_raw_tensors(i)
        if overrides:
            tensors.update(overrides)
        for sub, t in tensors.items():
            mname, _, pname = sub.rpartition('.')
            m = layer.get_submodule(mname) if mname else layer
            tv = t.to(self.dev, DT) if t.is_floating_point() else t.to(self.dev)
            m._parameters[pname] = nn.Parameter(tv, requires_grad=False)
        left = [n for n, p in layer.named_parameters() if p.device.type == 'meta']
        assert not left, f'layer {i} missing params: {left[:5]}'
        return layer

    def unload_layer(self, i):
        layer = self.model.layers[i]
        for m in layer.modules():
            for p, v in list(m._parameters.items()):
                if v is not None:
                    m._parameters[p] = nn.Parameter(torch.empty(v.shape, dtype=v.dtype, device='meta'), requires_grad=False)
        torch.cuda.empty_cache()

    def embed_ids(self, ids):
        """Raw BF16 embedding lookup followed by weight-less MuseGlimmerRMSNorm."""
        e = F.embedding(ids.cpu(), self.embed_w).to(self.dev, DT)
        return self.model.embed_tokens.embed_norm(e)

    def make_masks_and_rope(self, B, L):
        M = self.M
        dummy = torch.empty(B, L, self.hidden_size, device=self.dev, dtype=DT)
        pos = torch.arange(L, device=self.dev).unsqueeze(0)
        kw = dict(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos)
        cm = {
            'full_attention': M.create_causal_mask(**kw),
            'sliding_attention': M.create_sliding_window_causal_mask(**kw),
        }
        rope = self.model.rotary_emb(dummy, pos)
        return cm, rope, pos

    def run_layer(self, layer_idx, layer, h, mr):
        cm, rope, pos = mr
        ltype = self.cfg.layer_types[layer_idx]
        use_rope = bool(self.cfg.layer_rope_theta[layer_idx])
        return layer(
            h,
            attention_mask=cm[ltype],
            position_embeddings=rope if use_rope else None,
            position_ids=pos,
        )

    def final_hidden(self, h):
        return self.model.norm(h)

    def apply_logit_post(self, lg):
        if self.output_multiplier != 1.0:
            lg.mul_(self.output_multiplier)
        if self.softcap > 0.0:
            lg.div_(self.softcap).tanh_().mul_(self.softcap)
        return lg


@torch.no_grad()
def run_layer_batches(lm, layer_idx, layer, h_cpu, bs, hooks=None):
    """Run decoder layer across [N, L, H] CPU tensor in batches of size bs."""
    N, L, _ = h_cpu.shape
    h_out = torch.empty_like(h_cpu)
    mr = None
    mr_B = None
    handles = []
    if hooks:
        for sub_name, fn in hooks.items():
            m = layer.get_submodule(sub_name)
            handles.append(m.register_forward_pre_hook(fn))
    try:
        for s0 in range(0, N, bs):
            s1 = min(s0 + bs, N)
            B = s1 - s0
            if mr is None or mr_B != B:
                mr = lm.make_masks_and_rope(B, L)
                mr_B = B
            hb = h_cpu[s0:s1].to(lm.dev, DT)
            ho = lm.run_layer(layer_idx, layer, hb, mr)
            h_out[s0:s1] = ho.to(h_cpu.dtype).cpu()
            del hb, ho
    finally:
        for hd in handles:
            hd.remove()
    return h_out


@torch.no_grad()
def embed_corpus(lm, ids, bs=4):
    N, L = ids.shape
    out = torch.empty((N, L, lm.hidden_size), dtype=torch.bfloat16)
    for s0 in range(0, N, bs):
        s1 = min(s0 + bs, N)
        out[s0:s1] = lm.embed_ids(ids[s0:s1]).to(torch.bfloat16).cpu()
    return out


@torch.no_grad()
def eval_kld_against_ref(lm, he_cpu, ref, head_w_gpu, tok_chunk=256):
    """Evaluate KLD(ref_top64 || student) and top-1 agreement in VRAM-safe token chunks."""
    kld_sum, n_tok, top1_hit = 0.0, 0, 0
    T_ev = he_cpu.shape[1]
    for s0 in range(he_cpu.shape[0]):
        xn = lm.final_hidden(he_cpu[s0:s0 + 1].to(lm.dev, DT))
        for t0 in range(0, T_ev, tok_chunk):
            t1 = min(t0 + tok_chunk, T_ev)
            lg = F.linear(xn[:, t0:t1, :], head_w_gpu).float()
            lm.apply_logit_post(lg)
            lsm = F.log_softmax(lg, dim=-1)
            r_lp = ref['logp'][s0:s0 + 1, t0:t1].to(lm.dev, torch.float32)
            r_ix = ref['idx'][s0:s0 + 1, t0:t1].to(lm.dev, torch.long)
            s_lp = lsm.gather(-1, r_ix)
            p_ref = r_lp.exp()
            kld = (p_ref * (r_lp - s_lp)).sum(-1)
            kld_sum += kld.sum().item()
            top1_hit += (lsm.argmax(-1) == r_ix[..., 0]).sum().item()
            n_tok += int(kld.numel())
            del lg, lsm
        del xn
    return kld_sum / max(n_tok, 1), 100.0 * top1_hit / max(n_tok, 1), n_tok


# ======================================================================================
# Step 0: corpus (re-tokenize cal4a -> Muse-Glimmer)
# ======================================================================================

def cmd_corpus(args):
    from tokenizers import Tokenizer
    os.makedirs(args.work, exist_ok=True)
    src_corpus = torch.load(args.from_corpus, map_location='cpu')
    q_json = os.path.join(args.from_tok, 'tokenizer.json')
    if not os.path.isfile(q_json):
        q_json = os.path.join(args.from_tok, 'tokenizer-compat', 'tokenizer.json')
    q_tok = Tokenizer.from_file(q_json)
    m_tok = Tokenizer.from_file(os.path.join(args.src, 'tokenizer.json'))

    # Map Qwen4 chat/reasoning markers onto Muse-Glimmer's exact native chat_template.jinja tokens
    def clean_text(txt):
        txt = txt.replace('<|im_start|>system\n', '<|start|>system<|message|>')
        txt = txt.replace('<|im_start|>user\n', '<|start|>user<|message|>')
        txt = txt.replace('<|im_start|>assistant\n<think>\n', '<|start|>assistant to=self<|message|>')
        txt = txt.replace('<|im_start|>assistant\n<think>', '<|start|>assistant to=self<|message|>')
        txt = txt.replace('<|im_start|>assistant\n', '<|start|>assistant to=user<|message|>')
        txt = txt.replace('</think>\n', '<|eom|><|start|>assistant to=user<|message|>')
        txt = txt.replace('</think>', '<|eom|><|start|>assistant to=user<|message|>')
        txt = txt.replace('<|im_end|>\n', '<|eot|>')
        txt = txt.replace('<|im_end|>', '<|eot|>')
        return txt

    cfg_d = json.load(open(os.path.join(args.src, 'config.json')))
    bos_id = cfg_d.get('text_config', cfg_d).get('bos_token_id', None)

    def retok(mat, seq_len, n_max=None):
        rows = []
        buf = []
        for r in range(mat.shape[0]):
            txt = clean_text(q_tok.decode(mat[r].tolist(), skip_special_tokens=False))
            ids = m_tok.encode(txt, add_special_tokens=False).ids
            if bos_id is not None and (not buf):
                buf.append(int(bos_id))
            buf.extend(ids)
            while len(buf) >= seq_len:
                rows.append(buf[:seq_len])
                buf = buf[seq_len:]
                if bos_id is not None:
                    buf = [int(bos_id)] + buf
                if n_max and len(rows) >= n_max:
                    return torch.tensor(rows, dtype=torch.long)
        return torch.tensor(rows, dtype=torch.long)

    calib = retok(src_corpus['calib'], args.seq_len, n_max=args.n_calib)
    ev = retok(src_corpus['eval'], args.eval_len, n_max=args.n_eval)
    out = {'calib': calib, 'eval': ev, 'meta': {'src': args.from_corpus, 'tok': args.src}}
    torch.save(out, os.path.join(args.work, 'corpus.pt'))
    log(f'corpus saved: calib={tuple(calib.shape)} ({calib.numel():,} tok), eval={tuple(ev.shape)} ({ev.numel():,} tok)')


# ======================================================================================
# Step 1: P1 stats (teacher pass -> per-layer E[x^2], projection importance, ref_top64)
# ======================================================================================

@torch.no_grad()
def cmd_stats(args):
    lm = MuseGlimmerLM(args.src, attn_impl=args.attn)
    corp = torch.load(os.path.join(args.work, 'corpus.pt'), map_location='cpu')
    sdir = os.path.join(args.work, 'stats')
    os.makedirs(sdir, exist_ok=True)

    hc = None if args.eval_only else embed_corpus(lm, corp['calib'])
    he = embed_corpus(lm, corp['eval'])
    # Save teacher eval stream checkpoints every 4 layers (optional) or just run straight through
    for ip in range(lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(ip)
        if hc is not None:
            x2 = {
                'attn_in':   torch.zeros(lm.hidden_size, dtype=torch.float64),
                'o_proj':    torch.zeros(lm.q_dim, dtype=torch.float64),
                'mlp_in':    torch.zeros(lm.hidden_size, dtype=torch.float64),
                'down_proj': torch.zeros(lm.inter_size, dtype=torch.float64),
            }
            cnt = {'n': 0}

            def mk_hook(gname, count_tok=False):
                def _hook(_mod, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if count_tok:
                        cnt['n'] += x.shape[0]
                    x2[gname] += x.pow(2).sum(0).cpu().double()
                return _hook

            hooks = {
                'self_attn.q_proj': mk_hook('attn_in', count_tok=True),
                'self_attn.o_proj': mk_hook('o_proj'),
                'mlp.gate_proj':    mk_hook('mlp_in'),
                'mlp.down_proj':    mk_hook('down_proj'),
            }
            hc = run_layer_batches(lm, ip, layer, hc, args.bs, hooks=hooks)
            n_tok = max(cnt['n'], 1)
            ex2 = {k: (v / n_tok).float() for k, v in x2.items()}
            # Compute output energy E[||W x||^2] proxy per projection
            raw_t = lm.layer_raw_tensors(ip)
            imp = {}
            for proj, gname, _ in LAYER_PROJS:
                w2 = raw_t[f'{proj}.weight'].float().pow(2).sum(0)  # [K]
                imp[proj] = float((w2 * ex2[gname]).sum().item())
            torch.save({
                'layer': ip,
                'layer_type': lm.cfg.layer_types[ip],
                'n_tokens': n_tok,
                'ex2': ex2,
                'imp': imp,
            }, os.path.join(sdir, f'layer_{ip:02d}.pt'))
            del raw_t

        he = run_layer_batches(lm, ip, layer, he, max(args.bs, 4))
        lm.unload_layer(ip)
        log(f'P1 L{ip:02d}/{lm.n_layers - 1} ({lm.cfg.layer_types[ip][:4]}): {time.time() - t0:.1f}s')

    # Reference top-64 log-probs on held-out eval
    torch.cuda.empty_cache()
    head_w = lm.head_gpu()
    top_v, top_i = [], []
    N_ev, T_ev = he.shape[0], he.shape[1]
    for s0 in range(N_ev):
        xn = lm.final_hidden(he[s0:s0 + 1].to(lm.dev, DT))
        sv, si = [], []
        for t0 in range(0, T_ev, 256):
            t1 = min(t0 + 256, T_ev)
            lg = F.linear(xn[:, t0:t1, :], head_w).float()
            lm.apply_logit_post(lg)
            lsm = F.log_softmax(lg, dim=-1)
            v, idx = lsm.topk(64, dim=-1)
            sv.append(v.half().cpu())
            si.append(idx.int().cpu())
            del lg, lsm
        top_v.append(torch.cat(sv, 1))
        top_i.append(torch.cat(si, 1))
        del xn
    del head_w
    lm.free_head_gpu()
    ref = {'logp': torch.cat(top_v, 0), 'idx': torch.cat(top_i, 0)}
    torch.save(ref, os.path.join(args.work, 'ref_top64.pt'))
    log(f'P1 DONE: saved stats for {lm.n_layers} layers + ref_top64 {tuple(ref["idx"].shape)}')


# ======================================================================================
# Step 2: P2 empirical sensitivity scan (RTN one projection class at a time -> KLD)
# ======================================================================================

@torch.no_grad()
def cmd_sense(args):
    lm = MuseGlimmerLM(args.src, attn_impl=args.attn)
    corp = torch.load(os.path.join(args.work, 'corpus.pt'), map_location='cpu')
    ref = torch.load(os.path.join(args.work, 'ref_top64.pt'), map_location='cpu')
    n_seq = min(args.n_eval, corp['eval'].shape[0])
    ev_ids = corp['eval'][:n_seq]
    ref_sub = {'logp': ref['logp'][:n_seq], 'idx': ref['idx'][:n_seq]}
    he0 = embed_corpus(lm, ev_ids)

    classes = [c.strip() for c in args.classes.split(',') if c.strip()]
    results = {}

    for cname in classes:
        t0 = time.time()
        he = he0.clone()
        for ip in range(lm.n_layers):
            ov = {}
            if cname != 'none':
                raw_t = lm.layer_raw_tensors(ip)
                for proj, gname, pcls in LAYER_PROJS:
                    if pcls == cname:
                        w = raw_t[f'{proj}.weight']
                        seed = proj_seed(ip, gname, w.shape[1])
                        Q, _, _ = rtn_dense_chunked(w, args.codec, rotate=(args.codec != 'q8r'), seed=seed)
                        ov[f'{proj}.weight'] = Q.to(DT)
                del raw_t
            layer = lm.load_layer(ip, overrides=ov if ov else None)
            he = run_layer_batches(lm, ip, layer, he, max(args.bs, 4))
            lm.unload_layer(ip)
            del ov
        head_w = lm.head_gpu()
        kld, top1, ntok = eval_kld_against_ref(lm, he, ref_sub, head_w)
        del head_w
        lm.free_head_gpu()
        results[cname] = {'codec': args.codec, 'kld': round(kld, 6), 'top1_pct': round(top1, 2), 'n_tokens': ntok}
        log(f'P2 sense [{cname:10s} @ {args.codec}]: KLD={kld:.5f}, top1={top1:.2f}% ({time.time() - t0:.1f}s)')

    out_path = os.path.join(args.work, f'sense_{args.codec}.json')
    json.dump(results, open(out_path, 'w'), indent=2)
    log(f'P2 sense saved -> {out_path}')


# ======================================================================================
# Step 3: P3 sensitivity-aware knapsack allocator for 1x BC-250 GPU GiB budget
# ======================================================================================

def estimate_head_gib(vocab_size, hidden_size, head_mode, head_hot=65536):
    if head_mode == 'q8r':
        return vocab_size * hidden_size * C.BITS['q8r'] / 8.0 / (1024 ** 3)
    if head_mode == 'flashhead':
        # q8r lm_head + C=448 F16 centroids + U32 perm
        lm_b = vocab_size * hidden_size * C.BITS['q8r'] / 8.0
        extra = 448 * hidden_size * 2 + vocab_size * 4
        return (lm_b + extra) / (1024 ** 3)
    if head_mode == 'flashhead512':
        v_pad = ((vocab_size + 511) // 512) * 512
        lm_b = v_pad * hidden_size * C.BITS['q8r'] / 8.0
        extra = 512 * hidden_size * 2 + v_pad * 4
        return (lm_b + extra) / (1024 ** 3)
    if head_mode == 'bucket':
        n_hot = min((head_hot // 32) * 32, vocab_size)
        n_cold = vocab_size - n_hot
        lm_b = (n_hot * C.BITS['q8r'] + n_cold * C.BITS['nf4b']) * hidden_size / 8.0 + vocab_size * 4
        return lm_b / (1024 ** 3)
    raise ValueError(head_mode)


def cmd_alloc(args):
    from transformers import AutoConfig
    cfg_full = AutoConfig.from_pretrained(args.src)
    cfg = getattr(cfg_full, 'text_config', cfg_full)
    n_layers = int(cfg.num_hidden_layers)
    H = int(cfg.hidden_size)
    I = int(cfg.intermediate_size)
    V = int(cfg.vocab_size)
    q_dim = int(cfg.num_attention_heads) * int(cfg.head_dim)
    kv_dim = int(cfg.num_key_value_heads) * int(cfg.head_dim)

    proj_shapes = {
        'self_attn.q_proj':    (q_dim, H),
        'self_attn.k_proj':    (kv_dim, H),
        'self_attn.v_proj':    (kv_dim, H),
        'self_attn.gate_proj': (q_dim, H),
        'self_attn.o_proj':    (H, q_dim),
        'mlp.gate_proj':       (I, H),
        'mlp.up_proj':         (I, H),
        'mlp.down_proj':       (H, I),
    }

    # Empirical class KLD targets: load measured P2 KLD per class if given (total KLD when quantizing all 52
    # matrices of that class to pv3), else strong priors. Normalizing per-layer energy within each projection
    # ensures sum_layers(score) == class_kld, so marginal gain (de / db) is literally measured KLD saved per bit!
    class_kld = {
        'attn_q':    0.010,
        'attn_kv':   0.030,
        'attn_gate': 0.009,
        'attn_o':    0.041,
        'mlp_gate':  0.023,
        'mlp_up':    0.036,
        'mlp_down':  0.034,
    }
    if args.sense and os.path.isfile(args.sense):
        sd = json.load(open(args.sense))
        for cls in list(class_kld.keys()):
            if cls in sd and sd[cls]['kld'] > 0:
                class_kld[cls] = float(sd[cls]['kld'])
        log(f'P3 loaded empirical class KLD from {args.sense}: { {k: round(v, 5) for k, v in class_kld.items()} }')

    ladder = [c.strip() for c in args.ladder.split(',') if c.strip()]
    attn_floor = args.attn_floor
    if attn_floor and attn_floor not in ladder:
        raise ValueError(f'--attn-floor {attn_floor} not in ladder {ladder}')

    head_gib = estimate_head_gib(V, H, args.head_mode, args.head_hot)
    norms_gib = (n_layers * 4 + 1) * H * 4 / (1024 ** 3)  # ~0.005 GiB
    layers_budget_gib = args.target_gib - head_gib - norms_gib
    assert layers_budget_gib > 0, f'target_gib={args.target_gib} smaller than head ({head_gib:.2f} GiB)'
    target_bits = layers_budget_gib * (1024 ** 3) * 8.0

    # Pre-load layer stats and normalize raw energy within each projection class so different activation scales
    # (e.g. post-SiLU down_proj vs pre-norm up_proj) don't bias class-level allocation.
    layer_stats = []
    for ip in range(n_layers):
        st_path = os.path.join(args.work, 'stats', f'layer_{ip:02d}.pt')
        layer_stats.append(torch.load(st_path, map_location='cpu') if os.path.isfile(st_path) else None)

    class_raw = {cls: [] for cls in class_kld}
    raw_by_item = {}
    for ip in range(n_layers):
        st = layer_stats[ip]
        edge_boost = args.edge_boost if (ip < 2 or ip >= n_layers - 2) else (
            args.global_boost if cfg.layer_types[ip] == 'full_attention' else 1.0
        )
        for proj, _, pcls in LAYER_PROJS:
            R, K = proj_shapes[proj]
            npar = R * K
            imp_val = float(st['imp'][proj]) if (st and proj in st['imp']) else float(npar)
            w_raw = (max(imp_val, 1e-12) ** args.alpha) * edge_boost
            raw_by_item[(ip, proj)] = w_raw
            class_raw[pcls].append(w_raw)

    class_raw_sum = {cls: max(sum(vals), 1e-12) for cls, vals in class_raw.items()}

    items = []  # (layer, proj, pcls, npar, K, score, min_ci, max_ci)
    for ip in range(n_layers):
        for proj, _, pcls in LAYER_PROJS:
            R, K = proj_shapes[proj]
            npar = R * K
            # Exact calibrated KLD share at pv3 for this matrix; normalize by CODEC_ERR['pv3'] so
            # score * (CODEC_ERR[c0] - CODEC_ERR[c1]) equals predicted KLD reduction.
            score = (class_kld[pcls] * (raw_by_item[(ip, proj)] / class_raw_sum[pcls])) / CODEC_ERR['pv3']

            # Determine min/max codec indices in ladder
            if args.pin_kv_q8r and pcls == 'attn_kv' and 'q8r' in ladder:
                min_ci = ladder.index('q8r')
                max_ci = min_ci
            else:
                min_ci = ladder.index(attn_floor) if (attn_floor and pcls.startswith('attn_')) else 0
                max_ci = len(ladder) - 1
                if pcls.startswith('mlp_') and args.mlp_max in ladder:
                    max_ci = min(max_ci, ladder.index(args.mlp_max))
            items.append((ip, proj, pcls, npar, K, score, min_ci, max_ci))

    cur = [it[6] for it in items]
    cur_bits = sum(it[3] * C.bits_of(ladder[ci], it[4], args.scales) for it, ci in zip(items, cur))
    min_gib = cur_bits / 8.0 / (1024 ** 3)
    if cur_bits > target_bits:
        log(f'WARNING: floor allocation ({min_gib:.2f} GiB layers + {head_gib:.2f} GiB head = {min_gib + head_gib:.2f} GiB) '
            f'exceeds --target-gib {args.target_gib:.2f} GiB! Keeping floor.')

    heap = []
    for idx, (ip, proj, pcls, npar, K, sc, min_ci, max_ci) in enumerate(items):
        if cur[idx] < max_ci:
            c0, c1 = ladder[cur[idx]], ladder[cur[idx] + 1]
            db = npar * (C.bits_of(c1, K, args.scales) - C.bits_of(c0, K, args.scales))
            de = sc * (CODEC_ERR[c0] - CODEC_ERR[c1])
            heapq.heappush(heap, (-(de / max(db, 1.0)), idx, cur[idx] + 1))

    while heap and cur_bits < target_bits:
        _neg_gain, idx, nxt = heapq.heappop(heap)
        if cur[idx] != nxt - 1:
            continue
        ip, proj, pcls, npar, K, sc, min_ci, max_ci = items[idx]
        c_prev, c_new = ladder[nxt - 1], ladder[nxt]
        db = npar * (C.bits_of(c_new, K, args.scales) - C.bits_of(c_prev, K, args.scales))
        if cur_bits + db > target_bits + 2e7:
            continue
        cur[idx] = nxt
        cur_bits += db
        if nxt < max_ci:
            c2 = ladder[nxt + 1]
            db2 = npar * (C.bits_of(c2, K, args.scales) - C.bits_of(c_new, K, args.scales))
            de2 = sc * (CODEC_ERR[c_new] - CODEC_ERR[c2])
            heapq.heappush(heap, (-(de2 / max(db2, 1.0)), idx, nxt + 1))

    alloc_layers = {str(ip): {} for ip in range(n_layers)}
    by_codec = {c: 0 for c in ladder}
    by_class = {}
    layer_bytes = [0.0] * n_layers
    for idx, (ip, proj, pcls, npar, K, sc, min_ci, max_ci) in enumerate(items):
        cn = ladder[cur[idx]]
        alloc_layers[str(ip)][proj] = cn
        by_codec[cn] += 1
        by_class.setdefault(pcls, {})
        by_class[pcls][cn] = by_class[pcls].get(cn, 0) + 1
        layer_bytes[ip] += npar * C.bits_of(cn, K, args.scales) / 8.0

    total_layer_params = sum(it[3] for it in items)
    eff_bpw = cur_bits / total_layer_params
    layers_gib = cur_bits / 8.0 / (1024 ** 3)
    total_gpu_gib = layers_gib + head_gib + norms_gib

    # Compute suggested distributed splits (RTX 3080 ~7.9 GiB weight cap; 2x BC-250 balanced)
    cum = 0.0
    split_3080 = 0
    for ip, lb in enumerate(layer_bytes):
        if (cum + lb) / (1024 ** 3) <= 7.9:
            cum += lb
            split_3080 = ip + 1
        else:
            break

    out_obj = {
        'arch': 'muse_glimmer',
        'ladder': ladder,
        'scales': args.scales,
        'head_mode': args.head_mode,
        'head_hot': args.head_hot,
        'target_gib': round(args.target_gib, 3),
        'layers_gib': round(layers_gib, 3),
        'head_gib': round(head_gib, 3),
        'total_gpu_gib': round(total_gpu_gib, 3),
        'effective_layer_bpw': round(eff_bpw, 4),
        'counts': by_codec,
        'by_class': by_class,
        'suggested_splits': {
            'single_bc250_headroom_gib_at_13p5': round(13.5 - total_gpu_gib, 2),
            'rtx3080_plus_bc250_layers': [split_3080, n_layers - split_3080],
            'two_bc250_layers': [n_layers // 2, n_layers - n_layers // 2],
        },
        'layers': alloc_layers,
    }
    os.makedirs(args.work, exist_ok=True)
    out_path = os.path.join(args.work, f'{args.name}.json')
    json.dump(out_obj, open(out_path, 'w'), indent=2)
    log(f'P3 alloc saved -> {out_path}')
    log(f'   layers={layers_gib:.2f} GiB ({eff_bpw:.3f} bpw) + head({args.head_mode})={head_gib:.2f} GiB '
        f'=> TOTAL GPU = {total_gpu_gib:.2f} GiB (1x BC-250 headroom @13.5GiB: {13.5 - total_gpu_gib:.2f} GiB)')
    log(f'   codecs : {by_codec}')
    for cls, d in sorted(by_class.items()):
        log(f'   {cls:10s}: {d}')
    log(f'   3080+BC250 split: {split_3080}/{n_layers - split_3080} layers')


# ======================================================================================
# Step 4: P4 sequential student-propagated WHT-32 + GPTQ across all 52 layers
# ======================================================================================

@torch.no_grad()
def cmd_gptq(args):
    lm = MuseGlimmerLM(args.src, attn_impl=args.attn)
    corp = torch.load(os.path.join(args.work, 'corpus.pt'), map_location='cpu')
    alloc = json.load(open(os.path.join(args.work, f'{args.alloc}.json')))
    scales_mode = alloc.get('scales', 'fp16')
    qdir = os.path.join(args.work, f'q_{args.alloc}-{args.tag}')
    os.makedirs(qdir, exist_ok=True)

    hc = None if args.eval_only else embed_corpus(lm, corp['calib'])
    he = embed_corpus(lm, corp['eval'])
    sink_k = int(args.exclude_sinks)

    for ip in range(lm.n_layers):
        qpath = os.path.join(qdir, f'layer_{ip:02d}.pt')
        t0 = time.time()
        if os.path.isfile(qpath) and not args.force:
            log(f'P4 L{ip:02d}: reusing {qpath}')
            qd = torch.load(qpath, map_location='cpu')
            ov = {f'{proj}.weight': dequant_dense_record(qd['projs'][proj]) for proj, _, _ in LAYER_PROJS}
        else:
            assert hc is not None, f'missing {qpath} with --eval-only'
            # 1) Accumulate 4 shared Hessians directly ON GPU (2.0 GiB total -> avoids 50 GB PCIe transfers/layer!)
            H_map = {
                'attn_in':   torch.zeros((lm.hidden_size, lm.hidden_size), dtype=torch.float32, device=lm.dev),
                'o_proj':    torch.zeros((lm.q_dim, lm.q_dim), dtype=torch.float32, device=lm.dev),
                'mlp_in':    torch.zeros((lm.hidden_size, lm.hidden_size), dtype=torch.float32, device=lm.dev),
                'down_proj': torch.zeros((lm.inter_size, lm.inter_size), dtype=torch.float32, device=lm.dev),
            }

            def mk_h_hook(gname):
                def _hook(_mod, inp):
                    x = inp[0].detach().float()  # [B, L, K]
                    if sink_k > 0 and x.shape[1] > sink_k:
                        x = x[:, sink_k:, :]
                    x2d = x.reshape(-1, x.shape[-1])
                    H_map[gname].addmm_(x2d.T, x2d)
                return _hook

            layer = lm.load_layer(ip)
            hooks = {
                'self_attn.q_proj': mk_h_hook('attn_in'),
                'self_attn.o_proj': mk_h_hook('o_proj'),
                'mlp.gate_proj':    mk_h_hook('mlp_in'),
                'mlp.down_proj':    mk_h_hook('down_proj'),
            }
            _ = run_layer_batches(lm, ip, layer, hc, args.bs, hooks=hooks)
            lm.unload_layer(ip)
            # Move Hessians to CPU right after unloading layer so GPU VRAM is wide open for Cholesky + GPTQ
            H_map = {k: v.cpu() for k, v in H_map.items()}
            torch.cuda.empty_cache()
            t_h = time.time() - t0

            # 2) Quantize all 8 projections grouped by shared Hessian (computes U only 4 times/layer!)
            raw_t = lm.layer_raw_tensors(ip)
            layer_alloc = alloc['layers'][str(ip)]
            projs_saved = {}
            ov = {}

            by_group = {}
            for proj, gname, _ in LAYER_PROJS:
                by_group.setdefault(gname, []).append(proj)

            for gname, proj_list in by_group.items():
                H_cpu = H_map.pop(gname)
                K = H_cpu.shape[0]
                seed = proj_seed(ip, gname, K)

                # Separate rotated (pv3/nf4b/q6r) vs unrotated (q8r) projections sharing this Hessian
                rot_projs = [p for p in proj_list if layer_alloc[p] != 'q8r']
                q8_projs = [p for p in proj_list if layer_alloc[p] == 'q8r']

                # Unrotated q8r: fast RTN (or GPTQ if --gptq-q8r) — RTN for q8r has ~0.00003 MSE and saves a Cholesky!
                for proj in q8_projs:
                    w = raw_t[f'{proj}.weight']
                    Q, cd, sc = rtn_dense_chunked(w, 'q8r', rotate=False, seed=0, scales_mode='fp16', row_chunk=args.row_chunk)
                    projs_saved[proj] = {
                        'codec': 'q8r', 'rotate': False, 'seed': 0, 'scales_mode': 'fp16',
                        'codes': cd, 'scales': sc,
                    }
                    ov[f'{proj}.weight'] = Q.to(DT)

                if rot_projs:
                    U_gpu, diag_gpu, dead_gpu, s_gpu = prepare_gptq_U(
                        H_cpu, seed=seed, rotate=True, damp=args.damp,
                        cholesky_fp64=args.cholesky_fp64,
                        cholesky_fp64_device=args.cholesky_fp64_device,
                        dev=lm.dev,
                    )
                    for proj in rot_projs:
                        codec = layer_alloc[proj]
                        w = raw_t[f'{proj}.weight']
                        Q, cd, sc = gptq_dense_with_U(
                            w, U_gpu, diag_gpu, dead_gpu, s_gpu,
                            codec=codec, rotate=True, scales_mode=scales_mode,
                            row_chunk=args.row_chunk,
                        )
                        projs_saved[proj] = {
                            'codec': codec, 'rotate': True, 'seed': seed, 'scales_mode': scales_mode,
                            'codes': cd, 'scales': sc,
                        }
                        ov[f'{proj}.weight'] = Q.to(DT)
                    del U_gpu, diag_gpu, dead_gpu, s_gpu
                    torch.cuda.empty_cache()
                del H_cpu

            torch.save({'layer': ip, 'projs': projs_saved}, qpath)
            del raw_t, projs_saved
            log(f'P4 GPTQ L{ip:02d}/{lm.n_layers - 1}: H={t_h:.1f}s, total={time.time() - t0:.1f}s -> {qpath}')

        # 3) Propagate student calib + eval streams through quantized layer ip
        layer = lm.load_layer(ip, overrides=ov)
        if hc is not None:
            hc = run_layer_batches(lm, ip, layer, hc, args.bs)
        he = run_layer_batches(lm, ip, layer, he, max(args.bs, 4))
        lm.unload_layer(ip)
        del ov
        gc.collect()

    # 4) Final held-out KLD evaluation with q8r lm_head (exact match to FlashHead / q8r head)
    torch.cuda.empty_cache()
    ref = torch.load(os.path.join(args.work, 'ref_top64.pt'), map_location='cpu')
    head_raw = lm.head_cpu()
    head_q, _, _ = rtn_dense_chunked(head_raw, 'q8r', rotate=False, row_chunk=4096, dev=lm.dev)
    del head_raw
    head_q_gpu = head_q.to(lm.dev, DT)
    del head_q
    mean_kld, top1, n_tok = eval_kld_against_ref(lm, he, ref, head_q_gpu)
    del head_q_gpu
    torch.cuda.empty_cache()
    res = {
        'kld_top64': mean_kld, 'top1_agree_pct': top1, 'n_eval_tokens': n_tok,
        'alloc': args.alloc, 'tag': args.tag, 'cholesky_fp64': bool(args.cholesky_fp64),
        'exclude_sinks': sink_k, 'damp': float(args.damp),
    }
    json.dump(res, open(os.path.join(qdir, 'eval.json'), 'w'), indent=2)
    log(f'P4 EVAL DONE: KLD(top64) = {mean_kld:.5f}, top1_agree = {top1:.2f}% ({n_tok} tokens)')


# ======================================================================================
# Step 5: P6 pack BCQ v1 container (arch: muse_glimmer, per-layer safetensors!)
# ======================================================================================

def cmd_pack(args):
    lm = MuseGlimmerLM(args.src, attn_impl='sdpa')
    os.makedirs(args.out, exist_ok=True)
    ldir = os.path.join(args.out, 'layers')
    os.makedirs(ldir, exist_ok=True)

    n_layers = lm.n_layers
    H = lm.hidden_size
    V = lm.vocab_size

    cb_nf4 = P.NF4.astype(np.float32).tolist()
    cb_pv2 = C.gauss_codebook(16, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()
    cb_pv25 = C.gauss_codebook(32, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()
    cb_pv3 = C.gauss_codebook(64, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()

    trunk = {}
    tmeta = {}
    lmeta = []

    def add_raw_f32(store, rel_file, name, arr_t):
        arr = np.ascontiguousarray(arr_t.detach().cpu().float().numpy(), dtype=np.float32)
        key = name.replace('.', '__')
        store[key] = arr
        tmeta[name] = {
            'file': rel_file, 'key': key,
            'codec': 'raw', 'codec_id': 0, 'dtype': 'F32',
            'shape': list(arr.shape), 'nbytes': int(arr.nbytes), 'rotate': False, 'signs_key': '',
        }

    # Global norm in trunk.safetensors (plain RMSNorm, NOT 1+w!)
    add_raw_f32(trunk, 'trunk.safetensors', 'norm.weight', lm.get(lm.pfx + 'norm.weight', 'cpu'))
    save_st_numpy(trunk, os.path.join(args.out, 'trunk.safetensors'))

    total_layer_bytes = 0
    for ip in range(n_layers):
        t0 = time.time()
        qd = torch.load(os.path.join(args.qdir, f'layer_{ip:02d}.pt'), map_location='cpu')
        raw_t = lm.layer_raw_tensors(ip)
        rel_file = f'layers/layer_{ip:02d}.safetensors'
        lstore = {}
        lbytes = 0

        # 4 CenteredRMSNorms per layer: store (1.0 + w) pre-added matching Qwen4 BCQ convention!
        for nm in CENTERED_NORM_NAMES:
            add_raw_f32(lstore, rel_file, f'layers.{ip}.{nm}.weight', 1.0 + raw_t[f'{nm}.weight'].float())

        # Pack 8 dense projections + deduplicated per-layer WHT-32 sign masks
        seen_signs = set()
        l_codecs = {}
        for proj, gname, _ in LAYER_PROJS:
            rec = qd['projs'][proj]
            codec = rec['codec']
            rotate = bool(rec['rotate'])
            scales_mode = rec.get('scales_mode', 'fp16')
            cd = rec['codes'].numpy()
            sc = rec['scales'].numpy()
            K = cd.shape[1] * (2 if codec in P.PV else 1)
            N_rows = cd.shape[0]

            blob_u32, hi_w, sc_w, lpr = P.pack_matrix_xcoal(cd, sc, codec, expert_scales=scales_mode)
            blob_u8 = blob_u32.view(np.uint8)
            full_name = f'layers.{ip}.{proj}.weight'
            key = full_name.replace('.', '__')
            lstore[key] = blob_u8
            lbytes += int(blob_u8.nbytes)

            skey = ''
            if rotate:
                seed = int(rec['seed'])
                skey = f'signs__{seed}__{K}'
                if skey not in seen_signs:
                    lstore[skey] = torch_sign_words(K, seed)
                    seen_signs.add(skey)

            cid = P.CODEC_ID[codec] | (0x100 if scales_mode == 'u8' else 0)
            tmeta[full_name] = {
                'file': rel_file, 'key': key,
                'codec': codec, 'codec_id': int(cid), 'scales_mode': scales_mode,
                'shape': [int(N_rows), int(K)],
                'hi_off_words': int(hi_w), 'sc_off_words': int(sc_w), 'lpr': int(lpr),
                'nbytes': int(blob_u8.nbytes), 'rotate': rotate, 'signs_key': skey,
            }
            l_codecs[proj] = codec

        save_st_numpy(lstore, os.path.join(args.out, rel_file))
        total_layer_bytes += lbytes
        lmeta.append({
            'layer': ip,
            'file': rel_file,
            'layer_type': lm.cfg.layer_types[ip],
            'rope_theta': float(lm.cfg.layer_rope_theta[ip]),
            'weights_bytes': lbytes,
            'codecs': l_codecs,
        })
        log(f'P6 pack L{ip:02d}/{n_layers - 1}: {lbytes / 1048576:.1f} MiB ({time.time() - t0:.1f}s)')

    # Head: host-mmap raw BF16 embed_tokens + lm_head (flashhead | flashhead512 | bucket | q8r)
    head_tensors = {}
    emb_u16 = lm.embed_w.view(torch.uint16).numpy()
    head_tensors['embed_tokens_bf16'] = np.ascontiguousarray(emb_u16)
    tmeta['embed_tokens.weight'] = {
        'file': 'head.safetensors', 'key': 'embed_tokens_bf16',
        'codec': 'bf16_u16', 'codec_id': 0, 'shape': list(lm.embed_w.shape),
        'nbytes': int(emb_u16.nbytes), 'rotate': False, 'signs_key': '',
    }

    head_w = lm.head_cpu().float()
    hb_meta = None
    fh_meta = None

    if args.head_mode == 'bucket':
        n_hot = min((args.head_hot // 32) * 32, V)
        freq = np.zeros(V, dtype=np.int64)
        if args.corpus and os.path.isfile(args.corpus):
            corp = torch.load(args.corpus, map_location='cpu')
            for tk in ('calib', 'eval'):
                if tk in corp:
                    u, c = torch.unique(corp[tk], return_counts=True)
                    freq[u.numpy()] += c.numpy()
        # Keep Muse-Glimmer special tokens (>=200000) always hot!
        if V > 200000:
            freq[200000:min(V, 200256)] += 10**9
        order = np.argsort(-freq, kind='stable').astype(np.uint32)
        hot_ids = order[:n_hot]
        cold_ids = order[n_hot:]
        perm = np.concatenate([hot_ids, cold_ids]).astype(np.uint32)

        _, h_cd, h_sc = rtn_dense_chunked(head_w[hot_ids], 'q8r', rotate=False, row_chunk=4096)
        hb_u32, h_hi, h_scw, h_lpr = P.pack_matrix_xcoal(h_cd.numpy(), h_sc.numpy(), 'q8r')
        head_tensors['lm_head'] = hb_u32.view(np.uint8)
        tmeta['lm_head.weight'] = {
            'file': 'head.safetensors', 'key': 'lm_head',
            'codec': 'q8r', 'codec_id': P.CODEC_ID['q8r'], 'shape': [int(n_hot), H],
            'hi_off_words': h_hi, 'sc_off_words': h_scw, 'lpr': h_lpr,
            'nbytes': int(hb_u32.nbytes), 'rotate': False, 'signs_key': '',
        }

        c_seed = proj_seed(999, 'lm_head_cold', H)
        _, c_cd, c_sc = rtn_dense_chunked(head_w[cold_ids], 'nf4b', rotate=True, seed=c_seed, row_chunk=4096)
        cb_u32, c_hi, c_scw, c_lpr = P.pack_matrix_xcoal(c_cd.numpy(), c_sc.numpy(), 'nf4b')
        c_skey = f'signs__{c_seed}__{H}'
        head_tensors['lm_head_cold'] = cb_u32.view(np.uint8)
        head_tensors['hb_perm'] = perm
        head_tensors[c_skey] = torch_sign_words(H, c_seed)
        tmeta['lm_head_cold.weight'] = {
            'file': 'head.safetensors', 'key': 'lm_head_cold',
            'codec': 'nf4b', 'codec_id': P.CODEC_ID['nf4b'], 'shape': [int(V - n_hot), H],
            'hi_off_words': c_hi, 'sc_off_words': c_scw, 'lpr': c_lpr,
            'nbytes': int(cb_u32.nbytes), 'rotate': True, 'signs_key': c_skey,
        }
        hb_meta = {'n_hot': int(n_hot), 'cold': 'lm_head_cold.weight', 'perm_key': 'hb_perm'}
        head_gpu_bytes = int(hb_u32.nbytes + cb_u32.nbytes + perm.nbytes)
        log(f'head bucketed: {n_hot} hot q8r ({hb_u32.nbytes/1e6:.1f} MB) + {V - n_hot} cold nf4b ({cb_u32.nbytes/1e6:.1f} MB)')
    else:
        # q8r, flashhead (exact C=448 for 202048), or flashhead512 (pad to multiple of 512)
        if args.head_mode == 'flashhead512' and (V % 512 != 0):
            v_pad = ((V + 511) // 512) * 512
            pad_rows = torch.zeros((v_pad - V, H), dtype=head_w.dtype)
            head_w_eff = torch.cat([head_w, pad_rows], dim=0)
            n_clusters = 512
        else:
            head_w_eff = head_w
            v_pad = V
            n_clusters = args.fh_clusters

        _, h_cd, h_sc = rtn_dense_chunked(head_w_eff, 'q8r', rotate=False, row_chunk=4096)
        codes_i8 = (h_cd.numpy().astype(np.int16) - 128).astype(np.int8)
        scales_f16 = h_sc.numpy().astype(np.float16)

        if args.head_mode in ('flashhead', 'flashhead512'):
            assert v_pad % n_clusters == 0, f'V={v_pad} not divisible by C={n_clusters}'
            B_cl = v_pad // n_clusters
            W_deq = FH.dequant_q8r(codes_i8, scales_f16)
            perm, centroids_f16 = FH.balanced_spherical_kmeans(W_deq, C=n_clusters, full_iters=args.fh_iters)
            del W_deq
            new_codes = np.ascontiguousarray(codes_i8[perm])
            new_scales = np.ascontiguousarray(scales_f16[perm])
            blob_u8, hi_off, sc_off = FH.pack_q8r_rows(new_codes, new_scales)
            # Bit-exact parity self-check
            chk_c, chk_s = FH.unpack_q8r_rows(blob_u8, v_pad, H)
            inv_p = np.empty(v_pad, dtype=np.uint32)
            inv_p[perm] = np.arange(v_pad, dtype=np.uint32)
            assert np.array_equal(chk_c[inv_p], codes_i8), 'FlashHead bit-exact codes check failed!'
            assert np.array_equal(chk_s[inv_p].view(np.uint16), scales_f16.view(np.uint16)), 'FlashHead bit-exact scales check failed!'
            head_tensors['lm_head'] = blob_u8
            head_tensors['lm_head_perm'] = perm
            head_tensors['fh_centroids'] = centroids_f16
            tmeta['lm_head.weight'] = {
                'file': 'head.safetensors', 'key': 'lm_head',
                'codec': 'q8r', 'codec_id': P.CODEC_ID['q8r'], 'shape': [int(v_pad), H],
                'hi_off_words': int(hi_off), 'sc_off_words': int(sc_off), 'lpr': 1,
                'nbytes': int(blob_u8.nbytes), 'rotate': False, 'signs_key': '',
            }
            fh_meta = {
                'n_clusters': int(n_clusters), 'cluster_size': int(B_cl),
                'vocab_unpadded': int(V), 'centroids_key': 'fh_centroids', 'perm_key': 'lm_head_perm',
            }
            head_gpu_bytes = int(blob_u8.nbytes + perm.nbytes + centroids_f16.nbytes)
            log(f'head FlashHead (C={n_clusters}, B={B_cl}, V_pad={v_pad}): {head_gpu_bytes/1e6:.1f} MB (bit-exact verified)')
        else:
            hb_u32, h_hi, h_scw, h_lpr = P.pack_matrix_xcoal(h_cd.numpy(), h_sc.numpy(), 'q8r')
            head_tensors['lm_head'] = hb_u32.view(np.uint8)
            tmeta['lm_head.weight'] = {
                'file': 'head.safetensors', 'key': 'lm_head',
                'codec': 'q8r', 'codec_id': P.CODEC_ID['q8r'], 'shape': [int(V), H],
                'hi_off_words': h_hi, 'sc_off_words': h_scw, 'lpr': h_lpr,
                'nbytes': int(hb_u32.nbytes), 'rotate': False, 'signs_key': '',
            }
            head_gpu_bytes = int(hb_u32.nbytes)
            log(f'head full q8r: {head_gpu_bytes/1e6:.1f} MB')

    save_st_numpy(head_tensors, os.path.join(args.out, 'head.safetensors'))

    for fn in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        sp = os.path.join(args.src, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(args.out, fn))

    chat_template_rel = None
    tpl_dst = os.path.join(args.out, 'chat_template.jinja')
    src_tpl = os.path.join(args.src, 'chat_template.jinja')
    if os.path.isfile(src_tpl) and os.path.getsize(src_tpl) > 0:
        shutil.copy2(src_tpl, tpl_dst)
        chat_template_rel = 'chat_template.jinja'
    else:
        tc_path = os.path.join(args.src, 'tokenizer_config.json')
        if os.path.isfile(tc_path):
            tv = json.load(open(tc_path)).get('chat_template')
            if isinstance(tv, str) and tv.strip():
                with open(tpl_dst, 'w', encoding='utf-8') as f:
                    f.write(tv)
                chat_template_rel = 'chat_template.jinja'

    manifest = {
        'format_version': 1,
        'arch': 'muse_glimmer',
        'layout': 'XCOAL',
        'scale_group_size': 128,
        'rot_block_size': 32,
        'n_layers': n_layers,
        'chat_template': chat_template_rel,
        'model_config': {
            'hidden_size': H,
            'intermediate_size': lm.inter_size,
            'num_hidden_layers': n_layers,
            'num_attention_heads': lm.n_q_heads,
            'num_key_value_heads': lm.n_kv_heads,
            'head_dim': lm.head_dim,
            'vocab_size': V,
            'sliding_window': int(lm.cfg.sliding_window),
            'layer_types': list(lm.cfg.layer_types),
            'layer_rope_theta': [float(x) for x in lm.cfg.layer_rope_theta],
            'qk_scale_factor': float(lm.cfg.qk_scale_factor),
            'output_multiplier': float(lm.output_multiplier),
            'final_logit_softcapping': float(lm.softcap),
            'rms_norm_eps': float(lm.cfg.rms_norm_eps),
            'post_norm_eps': float(lm.cfg.post_norm_eps),
            'centered_norms_preadded': True,
            'embed_norm_weightless': True,
        },
        'codebooks': {
            'nf4': cb_nf4,
            'cb_pv2': cb_pv2, 'cb_pv25': cb_pv25, 'cb_pv3': cb_pv3,
        },
        'tensors': tmeta,
        'layers': lmeta,
    }
    if hb_meta is not None:
        manifest['head_bucket'] = hb_meta
    if fh_meta is not None:
        manifest['flashhead'] = fh_meta
    json.dump(manifest, open(os.path.join(args.out, 'bcq.json'), 'w'), indent=2)

    tot_gpu_gib = (total_layer_bytes + head_gpu_bytes) / (1024 ** 3)
    log(f'P6 pack DONE -> {args.out}: layers={total_layer_bytes / (1024**3):.2f} GiB + '
        f'head={head_gpu_bytes / (1024**3):.2f} GiB => TOTAL GPU={tot_gpu_gib:.2f} GiB')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True)
    ap.add_argument('--work', default='')
    ap.add_argument('--attn', default='sdpa', choices=('sdpa', 'eager'))
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_c = sub.add_parser('corpus')
    p_c.add_argument('--from-corpus', required=True)
    p_c.add_argument('--from-tok', required=True)
    p_c.add_argument('--seq-len', type=int, default=2048)
    p_c.add_argument('--eval-len', type=int, default=1024)
    p_c.add_argument('--n-calib', type=int, default=64)
    p_c.add_argument('--n-eval', type=int, default=24)

    p_s = sub.add_parser('stats')
    p_s.add_argument('--bs', type=int, default=2)
    p_s.add_argument('--eval-only', action='store_true')

    p_se = sub.add_parser('sense')
    p_se.add_argument('--codec', default='pv3', choices=('pv25', 'pv3', 'nf4b', 'q6r'))
    p_se.add_argument('--classes', default='none,attn_q,attn_kv,attn_gate,attn_o,mlp_gate,mlp_up,mlp_down')
    p_se.add_argument('--n-eval', type=int, default=8)
    p_se.add_argument('--bs', type=int, default=4)

    p_a = sub.add_parser('alloc')
    p_a.add_argument('--target-gib', type=float, default=11.5, help='Total GPU resident GiB incl. lm_head (default 11.5 for 1x BC-250)')
    p_a.add_argument('--ladder', default='pv3,nf4b,q6r,q8r')
    p_a.add_argument('--attn-floor', default='nf4b', help='Minimum codec for attention q/gate/o projections')
    p_a.add_argument('--mlp-max', default='nf4b', help='Maximum codec for MLP projections (avoids spending q6r on huge MLPs)')
    p_a.add_argument('--pin-kv-q8r', action='store_true', default=True)
    p_a.add_argument('--no-pin-kv-q8r', dest='pin_kv_q8r', action='store_false')
    p_a.add_argument('--scales', default='fp16', choices=('fp16', 'u8'))
    p_a.add_argument('--head-mode', default='flashhead', choices=('flashhead', 'flashhead512', 'bucket', 'q8r'))
    p_a.add_argument('--head-hot', type=int, default=65536)
    p_a.add_argument('--sense', default='', help='Optional sense_<codec>.json from P2')
    p_a.add_argument('--alpha', type=float, default=0.50)
    p_a.add_argument('--edge-boost', type=float, default=2.0)
    p_a.add_argument('--global-boost', type=float, default=1.25)
    p_a.add_argument('--name', default='alloc_mg_bc250_11p5g')

    p_g = sub.add_parser('gptq')
    p_g.add_argument('--alloc', required=True)
    p_g.add_argument('--tag', default='v1')
    p_g.add_argument('--bs', type=int, default=2)
    p_g.add_argument('--row-chunk', type=int, default=20480)
    p_g.add_argument('--damp', type=float, default=0.08)
    p_g.add_argument('--cholesky-fp64', action='store_true', default=False)
    p_g.add_argument('--no-cholesky-fp64', dest='cholesky_fp64', action='store_false')
    p_g.add_argument('--cholesky-fp64-device', default='cpu', choices=('cpu', 'gpu'))
    p_g.add_argument('--exclude-sinks', type=int, default=0)
    p_g.add_argument('--force', action='store_true')
    p_g.add_argument('--eval-only', action='store_true')

    p_p = sub.add_parser('pack')
    p_p.add_argument('--qdir', required=True)
    p_p.add_argument('--out', required=True)
    p_p.add_argument('--head-mode', default='flashhead', choices=('flashhead', 'flashhead512', 'bucket', 'q8r'))
    p_p.add_argument('--head-hot', type=int, default=65536)
    p_p.add_argument('--fh-clusters', type=int, default=448, help='Exact divisor of 202048 (448*451=202048)')
    p_p.add_argument('--fh-iters', type=int, default=4)
    p_p.add_argument('--corpus', default='', help='Optional corpus.pt for frequency-based bucketed lm_head')

    args = ap.parse_args()
    {
        'corpus': cmd_corpus,
        'stats': cmd_stats,
        'sense': cmd_sense,
        'alloc': cmd_alloc,
        'gptq': cmd_gptq,
        'pack': cmd_pack,
    }[args.cmd](args)


if __name__ == '__main__':
    main()
