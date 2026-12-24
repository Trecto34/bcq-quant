#!/usr/bin/env python3
"""bcq_inkling2: layer-major BCQ quantizer & packer for thinkingmachines/Inkling-2-Mini.

Supports:
  - Native NVFP4 (L0..19) + MXFP8 (L20..23) official checkpoint AND plain BF16 checkpoints.
  - 3-pass looped core (L6..17 x 3) with exact 3-pass routing mass + 3-pass Hessian accumulation.
  - Q4-Q6 BCQ expert ladder: pv3 (3.125 bpw) / nf4b (4.125 bpw) / q6r (6.125 bpw) with WHT-32 + GPTQ.
  - Dense attention projections in q8r, small/norm/conv/router/loop-controller tensors in raw F32.
  - Bucketed lm_head (hot q8r + cold nf4b with WHT-32) or full q8r, plus BF16 host-mmap embed_tokens.
  - Optional bundling of Adaptive-Harmonic-Inkling-2-Mini sidecar (inkling2_harmonic_adapter.{safetensors,json}).

Commands:
  corpus   re-tokenize cal4a corpus.pt (Qwen -> Inkling-2-Mini chat format)
  stats    P1 teacher pass (48 visits, 1 physical layer on GPU at a time) -> routing mass, E[x^2], ref_top64
  alloc    P3 routing-aware knapsack over 24 x 128 x 2 expert matrices (pv3 / nf4b / q6r)
  gptq     P4 sequential GPTQ (prelude -> 3-pass core Hessians & GPTQ -> coda -> held-out KLD)
  pack     P6 pack BCQ v1 container (arch: inkling2_loop) + optional Harmonic sidecar
"""
import argparse
import gc
import json
import math
import os
import re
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

DT = getattr(torch, os.environ.get('BCQ_DTYPE', 'float32'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Relative weighted error per codec (WHT-32 rotated, scale group 128).
# pv2/pv25/pv3/nf4b from BCQ P0.3 & codec_sweep; q6r (63 symmetric levels vs 16 NF4) is ~15x lower MSE than nf4b.
RATIO = {
    'gate_up': {'pv2': 0.104, 'pv25': 0.054, 'pv3': 0.0263, 'nf4b': 0.0078, 'q6r': 0.00050},
    'down':    {'pv2': 0.098, 'pv25': 0.051, 'pv3': 0.0258, 'nf4b': 0.0068, 'q6r': 0.00045},
}

# Dense projections quantized to q8r (unrotated row-major signed int8, 8.125 bpw)
DENSE_Q8R_NAMES = (
    'self_attn.q_proj.linear.weight',
    'self_attn.k_proj.linear.weight',
    'self_attn.v_proj.linear.weight',
    'self_attn.relative_position_bias.linear.weight',
    'self_attn.o_proj.gate_proj.weight',
    'self_attn.o_proj.linear.weight',
)

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def layer_seed(L, K):
    return zlib.crc32(f'bcq-ink-{L}-{K}'.encode())


def dequant_inkling_experts(sf, prefix, w_key, deinterleave=False, dtype=torch.float32, dev='cuda'):
    """Exact match to transformers.core_model_loading.Inkling2LoopDequantizeExperts + Interleave(dim=1)."""
    w = sf.get_tensor(prefix + w_key)
    keys = set(sf.keys())
    sc_key = prefix + w_key + '_scale'
    if sc_key not in keys:
        out = w.to(dtype)
        if deinterleave:
            s = list(out.shape)
            out = out.reshape(s[0], s[1] // 2, 2, s[2]).transpose(1, 2).reshape(s).contiguous()
        return out

    scale = sf.get_tensor(sc_key)
    amax_key = prefix + w_key + '_amax'
    denom_key = prefix + w_key + '_outer_scale_denominator'
    is_nvfp4 = amax_key in keys

    num_experts, rows = w.shape[:2]
    cols = w.shape[2] * 2 if is_nvfp4 else w.shape[2]
    out = torch.empty((num_experts, rows, cols), dtype=dtype)
    if is_nvfp4:
        amax = sf.get_tensor(amax_key).to(dev, torch.float32)
        denom = sf.get_tensor(denom_key).to(dev, torch.float32)
        ef = amax / denom
        e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=dev)
        b = torch.arange(256, dtype=torch.long, device=dev)
        lut = torch.stack((e2m1[b & 0xF], e2m1[b >> 4]), dim=-1)
    chunk = 16
    for s0 in range(0, num_experts, chunk):
        sl = slice(s0, min(s0 + chunk, num_experts))
        bs = scale[sl].to(dev, torch.float32)
        if is_nvfp4:
            codes = w[sl].to(dev, torch.uint8).long()
            vals = lut[codes].view(*bs.shape, 16) * bs[..., None]
            vals = vals * ef[sl, None, None, None]
        else:
            vals = w[sl].to(dev, torch.float32).view(*bs.shape, 32) * torch.exp2(bs - 127.0)[..., None]
        vals = vals.reshape(-1, rows, cols)
        if deinterleave:
            s = list(vals.shape)
            vals = vals.reshape(s[0], s[1] // 2, 2, s[2]).transpose(1, 2).reshape(s).contiguous()
        out[sl] = vals.to('cpu', dtype)
    return out


class Inkling2LM:
    """Layer-major HF Inkling2LoopTextModel loader (1 physical layer on GPU at a time)."""

    def __init__(self, src, dev='cuda'):
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        from transformers.models.inkling2_loop import modeling_inkling2_loop as M

        self.M = M
        self.src = src
        self.dev = dev
        cfg = AutoConfig.from_pretrained(src)
        self.cfg = getattr(cfg, 'text_config', cfg)
        self.cfg._attn_implementation = 'eager'
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            self.model = M.Inkling2LoopTextModel(self.cfg)
        torch.set_default_dtype(torch.float32)

        idx_path = os.path.join(src, 'model.safetensors.index.json')
        if os.path.isfile(idx_path):
            self.wmap = json.load(open(idx_path))['weight_map']
        else:
            st_file = 'model.safetensors'
            with safe_open(os.path.join(src, st_file), 'pt', device='cpu') as f:
                self.wmap = {k: st_file for k in f.keys()}
        self.files = {}
        self.pfx = 'model.llm.' if 'model.llm.embed.weight' in self.wmap else 'model.language_model.'
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.loop_start = int(self.cfg.loop_layer_index_start)
        self.loop_end = int(self.cfg.loop_layer_index_end)
        self.num_passes = int(self.cfg.loop_num_passes)
        self.hidden_size = int(self.cfg.hidden_size)
        self.n_experts = int(self.cfg.n_routed_experts)
        self.inter_size = int(self.cfg.intermediate_size)
        self.softcap = float(getattr(self.cfg, 'final_logit_softcapping', 30.0) or 0.0)

        # Resident small global modules (CPU embed, GPU norm/final_input/message_input)
        self.embed_w = self.get(self.pfx + 'embed.weight', 'cpu')
        self.embed_norm_w = self.get(self.pfx + 'embed_norm.weight', dev).to(DT)
        self.model.embed_tokens.embed_norm._parameters['weight'] = nn.Parameter(self.embed_norm_w, requires_grad=False)
        self.model.norm._parameters['weight'] = nn.Parameter(self.get(self.pfx + 'norm.weight', dev).to(DT), requires_grad=False)
        self.model.final_input._parameters['query'] = nn.Parameter(
            self.get(self.pfx + 'attn_res.output_query', dev).to(DT), requires_grad=False)
        # Merge message_input.query from cross_pass_queries + cross_pass_kv_queries
        q_main = self.get(self.pfx + 'middle_cycle_cross_pass_queries', dev).to(DT).unflatten(0, (-1, 2))
        q_kv = self.get(self.pfx + 'middle_cycle_cross_pass_kv_queries', dev).to(DT).unflatten(0, (-1, 2))
        merged_q = torch.cat([q_main[:, :1], q_kv, q_main[:, 1:]], dim=1).contiguous()
        self.model.message_input._parameters['query'] = nn.Parameter(merged_q, requires_grad=False)
        self.lm_head = None

    def _sf(self, name):
        f = self.wmap[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.src, f), 'pt', device='cpu')
        return self.files[f]

    def get(self, name, device='cpu'):
        return self._sf(name).get_tensor(name).to(device)

    def head(self):
        if self.lm_head is None:
            k = self.pfx + 'unembed.weight' if (self.pfx + 'unembed.weight') in self.wmap else 'lm_head.weight'
            self.lm_head = self.get(k, self.dev).to(DT)
        return self.lm_head

    def _layer_tensors(self, i):
        """Return dict {hf_submodule_param: tensor_cpu} for physical layer i."""
        p = f'{self.pfx}layers.{i}.'
        is_swa = i in self.cfg.local_layer_ids
        out = {}
        # Attn projections
        out['self_attn.q_proj.linear.weight'] = self.get(p + 'attn.wq_du.weight')
        out['self_attn.k_proj.linear.weight'] = self.get(p + 'attn.wk_dv.weight')
        out['self_attn.v_proj.linear.weight'] = self.get(p + 'attn.wv_dv.weight')
        out['self_attn.o_proj.linear.weight'] = self.get(p + 'attn.wo_ud.weight')
        out['self_attn.o_proj.gate_proj.weight'] = self.get(p + 'attn.gate_attn.weight')
        out['self_attn.sink_proj.weight'] = self.get(p + 'attn.attn_sink_proj.weight')
        out['self_attn.q_proj.norm.scale'] = self.get(p + 'attn.q_l2_clip.scale')
        out['self_attn.relative_position_bias.linear.weight'] = self.get(p + 'attn.wr_du.weight')
        out['self_attn.relative_position_bias.norm.scale'] = self.get(p + 'attn.rel_l2_clip.scale')
        out['self_attn.relative_position_bias.proj'] = self.get(p + 'attn.rel_logits_proj.proj')
        if is_swa:
            out['input_layernorm.weight'] = self.get(p + 'attn_norm.weight')
            out['self_attn.k_proj.sconv.conv1d.weight'] = self.get(p + 'attn.k_sconv.weight')
            out['self_attn.v_proj.sconv.conv1d.weight'] = self.get(p + 'attn.v_sconv.weight')
        else:
            out['q_input_layernorm.weight'] = self.get(p + 'q_input_norm.weight')
            out['k_input_layernorm.weight'] = self.get(p + 'k_input_norm.weight')
            out['v_input_layernorm.weight'] = self.get(p + 'v_input_norm.weight')
            out['self_attn.k_proj.sconv.static_weight'] = self.get(p + 'attn.k_sconv.static_w')
            out['self_attn.k_proj.sconv.weight_proj.weight'] = self.get(p + 'attn.k_sconv.weight_proj')
            out['self_attn.v_proj.sconv.static_weight'] = self.get(p + 'attn.v_sconv.static_w')
            out['self_attn.v_proj.sconv.weight_proj.weight'] = self.get(p + 'attn.v_sconv.weight_proj')
        # Post convs + norms + attn_res queries
        out['post_attention_convolution.conv1d.weight'] = self.get(p + 'attn_sconv.weight')
        out['post_mlp_convolution.conv1d.weight'] = self.get(p + 'mlp_sconv.weight')
        out['post_attention_layernorm.weight'] = self.get(p + 'mlp_norm.weight')
        out['mlp_input.query'] = self.get(f'{self.pfx}attn_res.mlp_queries.{i}')
        if i > 0:
            out['attention_input.query'] = self.get(f'{self.pfx}attn_res.attn_queries.{i - 1}')
        # Router
        out['mlp.gate.weight'] = self.get(p + 'mlp.gate.weight')
        out['mlp.gate.e_score_correction_bias'] = self.get(p + 'mlp.gate.bias')
        # Loop message gates
        if self.loop_start <= i < self.loop_end:
            for src_m, dst_m in (('attn', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'mlp')):
                out[f'{dst_m}_message_gate.down_proj.weight'] = self.get(f'{p}controllers.{src_m}.down_weight')
                out[f'{dst_m}_message_gate.forget_gate_proj.weight'] = self.get(f'{p}controllers.{src_m}.forget_weight')
                out[f'{dst_m}_message_gate.message_gate_proj.weight'] = self.get(f'{p}controllers.{src_m}.gain_weight')
        return out

    def load_experts_cpu(self, i):
        """Return dequantized (gate_up_proj [E, 2I, D], down_proj [E, D, I]) in DT on CPU."""
        p = f'{self.pfx}layers.{i}.mlp.experts.'
        sf = self._sf(p + 'w13_weight')
        gu = dequant_inkling_experts(sf, p, 'w13_weight', deinterleave=True, dtype=DT)
        dn = dequant_inkling_experts(sf, p, 'w2_weight', deinterleave=False, dtype=DT)
        return gu, dn

    def load_layer(self, i, overrides=None):
        """Materialize physical layer i onto GPU (DT), applying optional overrides dict."""
        layer = self.model.layers[i]
        tensors = self._layer_tensors(i)
        if overrides is None or 'mlp.experts.gate_up_proj' not in overrides or 'mlp.experts.down_proj' not in overrides:
            gu, dn = self.load_experts_cpu(i)
            tensors['mlp.experts.gate_up_proj'] = gu
            tensors['mlp.experts.down_proj'] = dn
        if overrides:
            tensors.update(overrides)
        for sub, t in tensors.items():
            mname, _, pname = sub.rpartition('.')
            m = layer.get_submodule(mname) if mname else layer
            tv = t.to(self.dev, DT) if t.is_floating_point() else t.to(self.dev)
            if pname in m._buffers:
                m._buffers[pname] = tv
            else:
                m._parameters[pname] = nn.Parameter(tv, requires_grad=False)
        for m in layer.modules():
            for b, v in list(m._buffers.items()):
                if v is not None and v.device.type != 'meta':
                    m._buffers[b] = v.to(self.dev)
        left = [n for n, p in layer.named_parameters() if p.device.type == 'meta']
        assert not left, f'layer {i} missing params: {left[:5]}'
        return layer

    def unload_layer(self, i):
        layer = self.model.layers[i]
        layer.mlp.experts.__dict__.pop('forward', None)
        for m in layer.modules():
            for p, v in list(m._parameters.items()):
                if v is not None:
                    m._parameters[p] = nn.Parameter(torch.empty(v.shape, dtype=v.dtype, device='meta'), requires_grad=False)
        torch.cuda.empty_cache()

    def embed_ids(self, ids):
        e = F.embedding(ids.cpu(), self.embed_w).to(self.dev, DT)
        return self.model.embed_tokens.embed_norm(e)

    def make_masks(self, B, L):
        M = self.M
        dummy = torch.empty(B, L, self.hidden_size, device=self.dev, dtype=DT)
        pos = torch.arange(L, device=self.dev).unsqueeze(0)
        kw = dict(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos)
        cm = {
            'full_attention': M.create_causal_mask(**kw),
            'sliding_attention': M.create_sliding_window_causal_mask(**kw),
            'linear_attention': M.create_recurrent_attention_mask(**kw),
        }
        rd = {
            'full_attention': M.get_relative_distance(dummy, None, is_sliding=False),
            'sliding_attention': M.get_relative_distance(dummy, None, is_sliding=True),
        }
        return cm, rd, pos

    def run_layer(self, layer, h, block_states, messages, masks):
        cm, rd, pos = masks
        am = cm[layer.attention_type]
        rdist = rd[layer.attention_type]
        cvm = cm['linear_attention']
        if messages is not None:
            return layer(h, block_states, messages, attention_mask=am, relative_distance=rdist, conv_mask=cvm, position_ids=pos)
        return layer(h, block_states, attention_mask=am, relative_distance=rdist, conv_mask=cvm, position_ids=pos)

    def logits(self, h, block_states, head=None):
        x = self.model.final_input(block_states, h)[0]
        x = self.model.norm(x)
        lg = F.linear(x, self.head() if head is None else head).float()
        if self.softcap > 0.0:
            lg.div_(self.softcap).tanh_().mul_(self.softcap)
        return lg

    def final_hidden(self, h, block_states):
        x = self.model.final_input(block_states, h)[0]
        return self.model.norm(x)


def patch_experts_cb(layer, cb):
    """Wrap Inkling2LoopExperts.forward to call cb(e_idx, x_gu, x_dn, w) while computing exact SoftcappedSwiGLU."""
    ex = layer.mlp.experts

    def fwd(hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        se = flat[order]
        ue, cnt = torch.unique_consecutive(se, return_counts=True)
        k = top_k_index.shape[-1]
        tok = order // k
        wflat = top_k_weights.reshape(-1)[order]
        offs = cnt.cumsum(0)
        s = 0
        for e_t, e_end in zip(ue.tolist(), offs.tolist()):
            if e_t >= ex.num_experts:
                s = e_end
                continue
            sl = slice(s, e_end)
            ti = tok[sl]
            wt = wflat[sl]
            x = hidden_states[ti]
            gu = F.linear(x, ex.gate_up_proj[e_t])
            mid = ex._apply_gate(gu)
            if cb is not None:
                cb(e_t, x, mid, wt)
            y = F.linear(mid, ex.down_proj[e_t]) * wt[:, None]
            out.index_add_(0, ti, y.to(out.dtype))
            s = e_end
        return out.to(hidden_states.dtype)

    ex.forward = fwd


# ======================================================================================
# Step 0: corpus (re-tokenize cal4a -> Inkling-2-Mini)
# ======================================================================================

def cmd_corpus(args):
    from tokenizers import Tokenizer
    os.makedirs(args.work, exist_ok=True)
    src_corpus = torch.load(args.from_corpus, map_location='cpu')
    q_json = os.path.join(args.from_tok, 'tokenizer.json')
    if not os.path.isfile(q_json):
        q_json = os.path.join(args.from_tok, 'tokenizer-compat', 'tokenizer.json')
    q_tok = Tokenizer.from_file(q_json)
    i_tok = Tokenizer.from_file(os.path.join(args.src, 'tokenizer.json'))

    def convert_text(txt):
        txt = txt.replace('<|im_start|>system\n', '<|message_system|><|content_text|>')
        txt = txt.replace('<|im_start|>user\n', '<|message_user|><|content_text|>')
        txt = txt.replace('<|im_start|>assistant\n', '<|message_model|>')
        txt = txt.replace('<|im_end|>\n', '<|end_message|>')
        txt = txt.replace('<|im_end|>', '<|end_message|>')
        txt = txt.replace('<think>\n', '<|content_thinking|>')
        txt = txt.replace('<think>', '<|content_thinking|>')
        txt = txt.replace('</think>\n', '<|content_text|>')
        txt = txt.replace('</think>', '<|content_text|>')
        return txt

    def retok(mat, seq_len, n_max=None):
        rows = []
        buf = []
        for r in range(mat.shape[0]):
            txt = convert_text(q_tok.decode(mat[r].tolist(), skip_special_tokens=False))
            ids = i_tok.encode(txt, add_special_tokens=False).ids
            buf.extend(ids)
            while len(buf) >= seq_len:
                rows.append(buf[:seq_len])
                buf = buf[seq_len:]
                if n_max and len(rows) >= n_max:
                    return torch.tensor(rows, dtype=torch.long)
        return torch.tensor(rows, dtype=torch.long)

    calib = retok(src_corpus['calib'], args.seq_len, n_max=args.n_calib)
    ev = retok(src_corpus['eval'], args.eval_len, n_max=args.n_eval)
    out = {'calib': calib, 'eval': ev, 'meta': {'src': args.from_corpus, 'tok': args.src}}
    torch.save(out, os.path.join(args.work, 'corpus.pt'))
    log(f'corpus saved: calib={tuple(calib.shape)} ({calib.numel():,} tok), eval={tuple(ev.shape)} ({ev.numel():,} tok)')


# ======================================================================================
# Stream helpers for 48-visit forward pass (CPU-backed residual & block_states)
# ======================================================================================

@torch.no_grad()
def run_one_layer_batches(lm, layer, h_cpu, bs_cpu, prev_bs_cpu, prev_h_cpu, loop_layer_idx, bs, dev='cuda'):
    """Run one physical layer across batches [N, L, D]; returns new h_cpu (same dtype/shape)."""
    N, L, D = h_cpu.shape
    h_out = torch.empty_like(h_cpu)
    masks = None
    for s0 in range(0, N, bs):
        s1 = min(s0 + bs, N)
        B = s1 - s0
        if masks is None or masks[0]['full_attention'].shape[0] != B:
            masks = lm.make_masks(B, L)
        hb = h_cpu[s0:s1].to(dev, DT)
        bsb = bs_cpu[s0:s1].to(dev, DT) if bs_cpu is not None and bs_cpu.shape[2] > 0 else hb.new_zeros(B, L, 0, D)
        msg = None
        if loop_layer_idx is not None and prev_h_cpu is not None:
            pb = prev_bs_cpu[s0:s1].to(dev, DT) if prev_bs_cpu is not None and prev_bs_cpu.shape[2] > 0 else hb.new_zeros(B, L, 0, D)
            ph = prev_h_cpu[s0:s1].to(dev, DT)
            msg = lm.model.message_input(pb, ph, loop_layer_idx)
        ho = lm.run_layer(layer, hb, bsb, msg, masks)
        h_out[s0:s1] = ho.to(h_cpu.dtype).cpu()
    return h_out


def append_block(bs_cpu, h_cpu):
    if bs_cpu is None or bs_cpu.shape[2] == 0:
        return h_cpu.unsqueeze(2).clone()
    return torch.cat([bs_cpu, h_cpu.unsqueeze(2)], dim=2)


# ======================================================================================
# Step 1: P1 stats (teacher 48-visit pass -> routing mass, E[x^2], ref_top64)
# ======================================================================================

@torch.no_grad()
def cmd_stats(args):
    lm = Inkling2LM(args.src)
    corp = torch.load(os.path.join(args.work, 'corpus.pt'), map_location='cpu')
    os.makedirs(os.path.join(args.work, 'stats'), exist_ok=True)

    # Concatenate calib + eval streams in BF16 on CPU (~1.6 GB total!) to run together or separate.
    # Run calib and eval separately to keep exact sequence lengths (2048 vs 1024).
    E, D, I = lm.n_experts, lm.hidden_size, lm.inter_size
    stats_c = {
        i: {
            'mass': torch.zeros(E, dtype=torch.float64),
            'count': torch.zeros(E, dtype=torch.int64),
            'gu_x2': torch.zeros(E, D, dtype=torch.float64),
            'dn_x2': torch.zeros(E, I, dtype=torch.float64),
        }
        for i in range(lm.n_layers)
    }

    def embed_all(ids):
        out = torch.empty((ids.shape[0], ids.shape[1], D), dtype=torch.bfloat16)
        for s0 in range(0, ids.shape[0], 4):
            s1 = min(s0 + 4, ids.shape[0])
            out[s0:s1] = lm.embed_ids(ids[s0:s1]).to(torch.bfloat16).cpu()
        return out

    hc = None if args.eval_only else embed_all(corp['calib'])
    he = embed_all(corp['eval'])
    bsc = None
    bse = None

    def run_visit(ip, hc, bsc, pbc, phc, he, bse, pbe, phe, loop_lidx, pass_tag):
        t0 = time.time()
        layer = lm.load_layer(ip)
        st = stats_c[ip]

        if hc is not None:
            def cb(e_idx, x, mid, wt):
                st['count'][e_idx] += x.shape[0]
                st['mass'][e_idx] += wt.float().sum().item()
                st['gu_x2'][e_idx] += x.float().pow(2).sum(0).cpu().double()
                st['dn_x2'][e_idx] += mid.float().pow(2).sum(0).cpu().double()

            patch_experts_cb(layer, cb)
            hc_next = run_one_layer_batches(lm, layer, hc, bsc, pbc, phc, loop_lidx, args.bs)
        else:
            hc_next = None
        # Eval without stats callback
        patch_experts_cb(layer, None)
        he_next = run_one_layer_batches(lm, layer, he, bse, pbe, phe, loop_lidx, max(args.bs, 4))
        is_bnd = bool(layer.is_block_boundary)
        lm.unload_layer(ip)
        if is_bnd:
            if hc is not None:
                bsc = append_block(bsc, hc)
            bse = append_block(bse, he)
        log(f'P1 L{ip:02d} {pass_tag}: {time.time() - t0:.1f}s (active={int((st["count"] > 0).sum())}/{E})')
        return hc_next, bsc, he_next, bse

    # Prelude L0..5
    for ip in range(0, lm.loop_start):
        hc, bsc, he, bse = run_visit(ip, hc, bsc, None, None, he, bse, None, None, None, 'pre')

    pre_hc, pre_bsc = hc, bsc
    pre_he, pre_bse = he, bse
    n_pre_blk = pre_bse.shape[2]

    # Core L6..17 x 3 passes
    for p in range(lm.num_passes):
        if p == 0:
            pbc = phc = pbe = phe = None
        else:
            pbc = bsc[:, :, n_pre_blk + 1:, :] if bsc is not None else None
            phc = hc
            pbe = bse[:, :, n_pre_blk + 1:, :]
            phe = he
            hc, bsc = pre_hc, pre_bsc
            he, bse = pre_he, pre_bse
        for off, ip in enumerate(range(lm.loop_start, lm.loop_end)):
            lidx = off if p > 0 else None
            hc, bsc, he, bse = run_visit(ip, hc, bsc, pbc, phc, he, bse, pbe, phe, lidx, f'p{p}')

    # Coda L18..23
    for ip in range(lm.loop_end, lm.n_layers):
        hc, bsc, he, bse = run_visit(ip, hc, bsc, None, None, he, bse, None, None, None, 'coda')

    # Save per-layer stats + compute weight norms for alloc
    if not args.eval_only:
        for ip in range(lm.n_layers):
            gu, dn = lm.load_experts_cpu(ip)
            st = stats_c[ip]
            cnt = st['count'].clamp_min(1).double()
            gu_ex2 = st['gu_x2'] / cnt[:, None]
            dn_ex2 = st['dn_x2'] / cnt[:, None]
            # Importance proxy: routing mass * E[||W x||^2] ≈ mass * sum_k (sum_r W[e,r,k]^2) * E[x_k^2]
            gu_w2 = gu.float().pow(2).sum(1).double()  # [E, D]
            dn_w2 = dn.float().pow(2).sum(1).double()  # [E, I]
            st['gu_imp'] = (st['mass'] * (gu_w2 * gu_ex2).sum(1)).float()
            st['dn_imp'] = (st['mass'] * (dn_w2 * dn_ex2).sum(1)).float()
            st['is_mxfp8'] = (ip >= 20)
            torch.save(st, os.path.join(args.work, 'stats', f'layer_{ip:02d}.pt'))
            del gu, dn

    # Reference top-64 logits on held-out eval (chunked over tokens to stay < 1.5 GiB VRAM!)
    torch.cuda.empty_cache()
    head_w = lm.head()
    top_v, top_i = [], []
    N_ev, T_ev = he.shape[0], he.shape[1]
    for s0 in range(N_ev):
        xn = lm.final_hidden(he[s0:s0 + 1].to(lm.dev, DT), bse[s0:s0 + 1].to(lm.dev, DT))
        sv, si = [], []
        for t0 in range(0, T_ev, 256):
            t1 = min(t0 + 256, T_ev)
            lg = F.linear(xn[:, t0:t1, :], head_w).float()
            if lm.softcap > 0.0:
                lg.div_(lm.softcap).tanh_().mul_(lm.softcap)
            lsm = F.log_softmax(lg, dim=-1)
            v, idx = lsm.topk(64, dim=-1)
            sv.append(v.half().cpu())
            si.append(idx.int().cpu())
            del lg, lsm
        top_v.append(torch.cat(sv, 1))
        top_i.append(torch.cat(si, 1))
        del xn
    ref = {'logp': torch.cat(top_v, 0), 'idx': torch.cat(top_i, 0)}
    torch.save(ref, os.path.join(args.work, 'ref_top64.pt'))
    log(f'P1 complete: saved stats for {lm.n_layers} layers + ref_top64 {tuple(ref["idx"].shape)}')


# ======================================================================================
# Step 2: P3 routing-aware knapsack allocator (pv3 / nf4b / q6r)
# ======================================================================================

def cmd_alloc(args):
    ladder = [c.strip() for c in args.ladder.split(',') if c.strip()]
    n_layers = 24
    E, D, I = 128, 2304, 1152
    params_gu = 2 * I * D
    params_dn = D * I

    # Weight multiplier: core layers (6..17) run 3x per token (6x with Harmonic), and L20..23 are native MXFP8 (8b source).
    # Note: routing mass ALREADY accumulates 3x across passes 0..2 for core layers 6..17!
    items = []  # (layer, proj, expert, params, imp)
    for ip in range(n_layers):
        st = torch.load(os.path.join(args.work, 'stats', f'layer_{ip:02d}.pt'), map_location='cpu')
        # Normalize within (layer, proj) then weight by layer importance:
        #   - Core layers (6..17) naturally have 3x mass; cap/temper via alpha
        #   - L20..23 native MXFP8 coda gets coda_boost (default 1.5x) so q6r protects its 8-bit native precision
        #   - L0..19 native NVFP4 gets max_codec capped if --cap-nvfp4 is set, or allowed q6r for hottest experts
        layer_boost = args.coda_boost if ip >= 20 else 1.0
        for proj, key, npar, K in (('gate_up', 'gu_imp', params_gu, D), ('down', 'dn_imp', params_dn, I)):
            imp = st[key].double().clamp_min(1e-12)
            # Blend normalized within-layer mass with global mass using alpha
            imp_norm = imp / imp.mean().clamp_min(1e-12)
            score = (imp_norm ** args.alpha) * (st['mass'].double().mean().clamp_min(1.0) ** args.lam) * layer_boost
            # For NVFP4 source layers (L0..19), q6r still reduces WHT-32 requant loss on hottest core experts,
            # while MXFP8 coda (L20..23) benefits most from q6r.
            max_c = len(ladder) - 1
            if args.nvfp4_max_codec and ip < 20 and args.nvfp4_max_codec in ladder:
                max_c = ladder.index(args.nvfp4_max_codec)
            for e in range(E):
                items.append((ip, proj, e, npar, K, float(score[e]), max_c))

    # Start every matrix at ladder[0], greedily upgrade by max (delta_err / delta_bits) until target bpw reached.
    cur = [0] * len(items)
    total_params = sum(it[3] for it in items)
    target_bits = args.bpw * total_params
    cur_bits = sum(it[3] * C.bits_of(ladder[0], it[4], args.scales) for it in items)

    import heapq
    heap = []
    for idx, (ip, proj, e, npar, K, sc, max_c) in enumerate(items):
        if max_c > 0:
            c0, c1 = ladder[0], ladder[1]
            db = npar * (C.bits_of(c1, K, args.scales) - C.bits_of(c0, K, args.scales))
            de = sc * (RATIO[proj][c0] - RATIO[proj][c1])
            heapq.heappush(heap, (-(de / max(db, 1.0)), idx, 1))

    while heap and cur_bits < target_bits:
        neg_gain, idx, nxt = heapq.heappop(heap)
        if cur[idx] != nxt - 1:
            continue
        ip, proj, e, npar, K, sc, max_c = items[idx]
        c_prev, c_new = ladder[nxt - 1], ladder[nxt]
        db = npar * (C.bits_of(c_new, K, args.scales) - C.bits_of(c_prev, K, args.scales))
        if cur_bits + db > target_bits + 1e7:
            continue
        cur[idx] = nxt
        cur_bits += db
        if nxt < max_c:
            c2 = ladder[nxt + 1]
            db2 = npar * (C.bits_of(c2, K, args.scales) - C.bits_of(c_new, K, args.scales))
            de2 = sc * (RATIO[proj][c_new] - RATIO[proj][c2])
            heapq.heappush(heap, (-(de2 / max(db2, 1.0)), idx, nxt + 1))

    alloc = {str(ip): {'gate_up': [''] * E, 'down': [''] * E} for ip in range(n_layers)}
    counts = {c: 0 for c in ladder}
    coda_counts = {c: 0 for c in ladder}
    core_counts = {c: 0 for c in ladder}
    for idx, (ip, proj, e, npar, K, sc, max_c) in enumerate(items):
        cn = ladder[cur[idx]]
        alloc[str(ip)][proj][e] = cn
        counts[cn] += 1
        if ip >= 20:
            coda_counts[cn] += 1
        elif 6 <= ip < 18:
            core_counts[cn] += 1

    eff_bpw = cur_bits / total_params
    exp_gib = cur_bits / 8.0 / (1024 ** 3)
    out_obj = {
        'arch': 'inkling2_loop',
        'ladder': ladder,
        'scales': args.scales,
        'target_bpw': args.bpw,
        'effective_bpw': round(eff_bpw, 4),
        'experts_gib': round(exp_gib, 3),
        'counts': counts,
        'core_counts': core_counts,
        'coda_counts': coda_counts,
        'layers': alloc,
    }
    out_path = os.path.join(args.work, f'{args.name}.json')
    json.dump(out_obj, open(out_path, 'w'), indent=2)
    log(f'P3 alloc saved -> {out_path}: eff_bpw={eff_bpw:.4f} experts={exp_gib:.2f} GiB')
    log(f'   all : {counts}')
    log(f'   core: {core_counts}')
    log(f'   coda: {coda_counts}')


# ======================================================================================
# Step 3: P4 sequential GPTQ (prelude -> 3-pass core Hessians -> coda -> held-out KLD)
# ======================================================================================

def quant_dense_q8r(W, row_chunk=16384):
    """Quantize 2D [N, K] dense weight to unrotated q8r in VRAM-safe row chunks."""
    N, K = W.shape
    grp = C.xcoal_groups(K, 'q8r')
    if N <= row_chunk:
        Q, codes, sc = C.rtn(W.unsqueeze(0).float().cuda(), 'q8r', grp)
        return Q[0].cpu(), codes[0].cpu(), sc[0].cpu()
    qs, cds, scs = [], [], []
    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        Q, codes, sc = C.rtn(W[r0:r1].unsqueeze(0).float().cuda(), 'q8r', grp)
        qs.append(Q[0].cpu())
        cds.append(codes[0].cpu())
        scs.append(sc[0].cpu())
        del Q, codes, sc
    return torch.cat(qs, 0), torch.cat(cds, 0), torch.cat(scs, 0)


def quant_experts_gptq(W_cpu, H_cpu, codecs_list, seed, scales_mode='fp16', chunk=16):
    """WHT-32 rotate + batched GPTQ across E=128 experts grouped by codec, in VRAM-safe chunks."""
    E, R, K = W_cpu.shape
    s_rot = C.signs(K, seed, 'cuda')
    What = torch.empty_like(W_cpu, dtype=torch.float32)
    codes_out = [None] * E
    scales_out = [None] * E

    by_codec = {}
    for e, c in enumerate(codecs_list):
        by_codec.setdefault(c, []).append(e)

    for codec, idxs in by_codec.items():
        grp = C.xcoal_groups(K, codec)
        cb = C.gauss_codebook(C.PV_K[codec], 'cuda') if codec in C.PV_K else None
        for c0 in range(0, len(idxs), chunk):
            sub = idxs[c0:c0 + chunk]
            Wc = W_cpu[sub].cuda().float()
            Hc = H_cpu[sub].cuda().float()
            Wr = C.rot(Wc, s_rot)
            Hr = C.rot_hessian(Hc, s_rot)
            del Wc, Hc
            # Adaptive damping: cold experts with tiny trace get slightly higher damping
            tr = torch.diagonal(Hr, dim1=-2, dim2=-1).sum(-1)
            damp = torch.where(tr < 1e2, torch.full_like(tr, 0.15), torch.full_like(tr, 0.08))
            Qr, cd, sc = C.gptq(Wr, Hr, codec, grp, cb=cb, damp=damp)
            if scales_mode == 'u8':
                # Note: Inkling K=2304 (ng=18) / I=1152 (ng=9) uses fp16 scales by default
                sc_eff = C.u8_scales(sc)
                sc = sc_eff.half()
            Wu = C.unrot(Qr, s_rot).cpu()
            cd_cpu = cd.cpu()
            sc_cpu = sc.cpu()
            for j, e_idx in enumerate(sub):
                What[e_idx] = Wu[j]
                codes_out[e_idx] = cd_cpu[j]
                scales_out[e_idx] = sc_cpu[j]
            del Wr, Hr, Qr, cd, sc, Wu
            torch.cuda.empty_cache()
    return What, codes_out, scales_out


@torch.no_grad()
def cmd_gptq(args):
    lm = Inkling2LM(args.src)
    corp = torch.load(os.path.join(args.work, 'corpus.pt'), map_location='cpu')
    alloc = json.load(open(os.path.join(args.work, f'{args.alloc}.json')))
    scales_mode = alloc.get('scales', 'fp16')
    qdir = os.path.join(args.work, f'q_{args.alloc}-{args.tag}')
    hdir = os.path.join(args.work, f'ck_H_{args.tag}')
    os.makedirs(qdir, exist_ok=True)
    os.makedirs(hdir, exist_ok=True)

    E, D, I = lm.n_experts, lm.hidden_size, lm.inter_size

    def embed_all(ids):
        out = torch.empty((ids.shape[0], ids.shape[1], D), dtype=torch.bfloat16)
        for s0 in range(0, ids.shape[0], 4):
            s1 = min(s0 + 4, ids.shape[0])
            out[s0:s1] = lm.embed_ids(ids[s0:s1]).to(torch.bfloat16).cpu()
        return out

    hc = None if args.eval_only else embed_all(corp['calib'])
    he = embed_all(corp['eval'])
    bsc = None
    bse = None

    def quantize_and_save_layer(ip, H_gu, H_dn):
        qpath = os.path.join(qdir, f'layer_{ip:02d}.pt')
        t0 = time.time()
        # 1) Dense q8r projections
        raw_t = lm._layer_tensors(ip)
        dense_q = {}
        dense_ov = {}
        for dn in DENSE_Q8R_NAMES:
            Q, cd, sc = quant_dense_q8r(raw_t[dn])
            dense_q[dn] = {'codec': 'q8r', 'rotate': False, 'codes': cd, 'scales': sc}
            dense_ov[dn] = Q.to(DT)
        # 2) MoE experts WHT-32 + GPTQ
        gu_w, dn_w = lm.load_experts_cpu(ip)
        gu_codecs = alloc['layers'][str(ip)]['gate_up']
        dn_codecs = alloc['layers'][str(ip)]['down']
        gu_seed = layer_seed(ip, D)
        dn_seed = layer_seed(ip, I)
        gu_hat, gu_cd, gu_sc = quant_experts_gptq(gu_w, H_gu, gu_codecs, gu_seed, scales_mode, chunk=args.chunk)
        dn_hat, dn_cd, dn_sc = quant_experts_gptq(dn_w, H_dn, dn_codecs, dn_seed, scales_mode, chunk=args.chunk)
        torch.save({
            'layer': ip,
            'dense': dense_q,
            'gate_up': {'codecs': gu_codecs, 'codes': gu_cd, 'scales': gu_sc, 'seed': gu_seed, 'rotate': True},
            'down':    {'codecs': dn_codecs, 'codes': dn_cd, 'scales': dn_sc, 'seed': dn_seed, 'rotate': True},
        }, qpath)
        dense_ov['mlp.experts.gate_up_proj'] = gu_hat.to(DT)
        dense_ov['mlp.experts.down_proj'] = dn_hat.to(DT)
        log(f'P4 GPTQ L{ip:02d}: quantized in {time.time() - t0:.1f}s -> {qpath}')
        return dense_ov

    def load_saved_overrides(ip):
        d = torch.load(os.path.join(qdir, f'layer_{ip:02d}.pt'), map_location='cpu')
        ov = {}
        for dn, rec in d['dense'].items():
            # Dequant q8r back to DT for student propagation
            cd = (rec['codes'].float() - 128.0)
            sc = rec['scales'].float()
            ov[dn] = (cd * sc.repeat_interleave(128, dim=1)[:, :cd.shape[1]]).to(DT)
        for pname, key, K, R in (('mlp.experts.gate_up_proj', 'gate_up', D, 2 * I),
                                 ('mlp.experts.down_proj', 'down', I, D)):
            rec = d[key]
            s_rot = C.signs(K, rec['seed'], 'cuda')
            What = torch.empty((E, R, K), dtype=DT)
            for e in range(E):
                codec = rec['codecs'][e]
                grp = C.xcoal_groups(K, codec).cuda()
                cd = rec['codes'][e].cuda()
                sc = rec['scales'][e].cuda().float()
                sk = sc[:, grp]
                if codec in C.PV_K:
                    cb = C.gauss_codebook(C.PV_K[codec], 'cuda')
                    Wr = cb[cd.long()].reshape(R, K) * sk
                elif codec == 'q6r':
                    Wr = (cd.float() - 32.0) * sk
                elif codec == 'nf4b':
                    Wr = C.NF4.cuda()[cd.long()] * sk
                else:
                    Wr = (cd.float() - 128.0) * sk
                What[e] = C.unrot(Wr, s_rot).to(DT).cpu()
            ov[pname] = What
        return ov

    def accum_hessians(ip, hc, bsc, pbc, phc, loop_lidx, H_gu, H_dn):
        layer = lm.load_layer(ip)

        def cb(e_idx, x, mid, wt):
            xf = x.float()
            mf = mid.float()
            H_gu[e_idx] += (xf.T @ xf).cpu()
            H_dn[e_idx] += (mf.T @ mf).cpu()

        patch_experts_cb(layer, cb)
        hc_next = run_one_layer_batches(lm, layer, hc, bsc, pbc, phc, loop_lidx, args.bs)
        patch_experts_cb(layer, None)
        is_bnd = bool(layer.is_block_boundary)
        lm.unload_layer(ip)
        return hc_next, is_bnd

    def propagate_quant(ip, ov, hc, bsc, pbc, phc, he, bse, pbe, phe, loop_lidx):
        layer = lm.load_layer(ip, overrides=ov)
        patch_experts_cb(layer, None)
        hc_n = run_one_layer_batches(lm, layer, hc, bsc, pbc, phc, loop_lidx, args.bs) if hc is not None else None
        he_n = run_one_layer_batches(lm, layer, he, bse, pbe, phe, loop_lidx, max(args.bs, 4))
        is_bnd = bool(layer.is_block_boundary)
        lm.unload_layer(ip)
        if is_bnd:
            if hc is not None:
                bsc = append_block(bsc, hc)
            bse = append_block(bse, he)
        return hc_n, bsc, he_n, bse

    # ---- 1. Prelude L0..5 (sequential student GPTQ) ----
    for ip in range(0, lm.loop_start):
        qpath = os.path.join(qdir, f'layer_{ip:02d}.pt')
        if os.path.isfile(qpath) and not args.force:
            log(f'P4 L{ip:02d} pre: reusing {qpath}')
            ov = load_saved_overrides(ip)
        else:
            H_gu = torch.zeros((E, D, D), dtype=torch.float32)
            H_dn = torch.zeros((E, I, I), dtype=torch.float32)
            accum_hessians(ip, hc, bsc, None, None, None, H_gu, H_dn)
            ov = quantize_and_save_layer(ip, H_gu, H_dn)
            del H_gu, H_dn
            gc.collect()
        hc, bsc, he, bse = propagate_quant(ip, ov, hc, bsc, None, None, he, bse, None, None, None)
        del ov
        gc.collect()

    pre_hc, pre_bsc = hc, bsc
    pre_he, pre_bse = he, bse
    n_pre_blk = pre_bse.shape[2]

    # ---- 2. Core L6..17 (accumulate exact 3-pass Hessians on teacher core, then quantize, then propagate student!) ----
    core_all_done = all(os.path.isfile(os.path.join(qdir, f'layer_{ip:02d}.pt')) for ip in range(lm.loop_start, lm.loop_end))
    if not core_all_done or args.force:
        log('P4 Core L6..17: accumulating 3-pass Hessians across passes 0, 1, 2...')
        thc, tbsc = pre_hc, pre_bsc
        for p in range(lm.num_passes):
            if p == 0:
                pbc = phc = None
            else:
                pbc = tbsc[:, :, n_pre_blk + 1:, :]
                phc = thc
                thc, tbsc = pre_hc, pre_bsc
            for off, ip in enumerate(range(lm.loop_start, lm.loop_end)):
                t0 = time.time()
                hfile = os.path.join(hdir, f'H_{ip:02d}.pt')
                if p == 0:
                    H_gu = torch.zeros((E, D, D), dtype=torch.float32)
                    H_dn = torch.zeros((E, I, I), dtype=torch.float32)
                else:
                    hd = torch.load(hfile, map_location='cpu')
                    H_gu, H_dn = hd['gu'], hd['dn']
                    del hd
                thc_next, is_bnd = accum_hessians(ip, thc, tbsc, pbc, phc, off if p > 0 else None, H_gu, H_dn)
                if is_bnd:
                    tbsc = append_block(tbsc, thc)
                thc = thc_next
                if p < lm.num_passes - 1:
                    torch.save({'gu': H_gu, 'dn': H_dn}, hfile)
                    log(f'P4 Core H L{ip:02d} p{p}: {time.time() - t0:.1f}s -> {hfile}')
                else:
                    # Final pass (p == 2): quantize layer ip immediately and clean up H file!
                    log(f'P4 Core H L{ip:02d} p{p}: {time.time() - t0:.1f}s -> running GPTQ')
                    ov = quantize_and_save_layer(ip, H_gu, H_dn)
                    del ov
                    if os.path.isfile(hfile):
                        os.remove(hfile)
                del H_gu, H_dn
                gc.collect()
        del thc, tbsc
        gc.collect()

    # Propagate student streams through quantized Core L6..17 x 3 passes
    log('P4 Core L6..17: propagating quantized core across passes 0, 1, 2...')
    for p in range(lm.num_passes):
        if p == 0:
            pbc = phc = pbe = phe = None
        else:
            pbc = bsc[:, :, n_pre_blk + 1:, :] if bsc is not None else None
            phc = hc
            pbe = bse[:, :, n_pre_blk + 1:, :]
            phe = he
            hc, bsc = pre_hc, pre_bsc
            he, bse = pre_he, pre_bse
        for off, ip in enumerate(range(lm.loop_start, lm.loop_end)):
            ov = load_saved_overrides(ip)
            hc, bsc, he, bse = propagate_quant(ip, ov, hc, bsc, pbc, phc, he, bse, pbe, phe, off if p > 0 else None)
            del ov
            gc.collect()
        log(f'P4 Core student pass {p} done')

    # ---- 3. Coda L18..23 (sequential student GPTQ on quantized-core streams!) ----
    for ip in range(lm.loop_end, lm.n_layers):
        qpath = os.path.join(qdir, f'layer_{ip:02d}.pt')
        if os.path.isfile(qpath) and not args.force:
            log(f'P4 L{ip:02d} coda: reusing {qpath}')
            ov = load_saved_overrides(ip)
        else:
            H_gu = torch.zeros((E, D, D), dtype=torch.float32)
            H_dn = torch.zeros((E, I, I), dtype=torch.float32)
            accum_hessians(ip, hc, bsc, None, None, None, H_gu, H_dn)
            ov = quantize_and_save_layer(ip, H_gu, H_dn)
            del H_gu, H_dn
            gc.collect()
        hc, bsc, he, bse = propagate_quant(ip, ov, hc, bsc, None, None, he, bse, None, None, None)
        del ov
        gc.collect()

    # ---- 4. Evaluate held-out KLD (with q8r lm_head vs teacher ref_top64, chunked to stay < 1.5 GiB) ----
    torch.cuda.empty_cache()
    ref = torch.load(os.path.join(args.work, 'ref_top64.pt'), map_location='cpu')
    head_q, _, _ = quant_dense_q8r(lm.head().cpu())
    lm._head = None
    torch.cuda.empty_cache()
    head_q = head_q.to(lm.dev, DT)
    kld_sum, n_tok, top1_hit = 0.0, 0, 0
    T_ev = he.shape[1]
    for s0 in range(he.shape[0]):
        xn = lm.final_hidden(he[s0:s0 + 1].to(lm.dev, DT), bse[s0:s0 + 1].to(lm.dev, DT))
        for t0 in range(0, T_ev, 256):
            t1 = min(t0 + 256, T_ev)
            lg = F.linear(xn[:, t0:t1, :], head_q).float()
            if lm.softcap > 0.0:
                lg.div_(lm.softcap).tanh_().mul_(lm.softcap)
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
    mean_kld = kld_sum / max(n_tok, 1)
    top1 = 100.0 * top1_hit / max(n_tok, 1)
    res = {'kld_top64': mean_kld, 'top1_agree_pct': top1, 'n_eval_tokens': n_tok, 'alloc': args.alloc, 'tag': args.tag}
    json.dump(res, open(os.path.join(qdir, 'eval.json'), 'w'), indent=2)
    log(f'P4 EVAL DONE: KLD(top64) = {mean_kld:.5f}, top1_agree = {top1:.2f}% ({n_tok} tokens)')
    if os.path.isdir(hdir):
        shutil.rmtree(hdir, ignore_errors=True)


# ======================================================================================
# Step 4: P6 pack BCQ v1 container (arch: inkling2_loop) + Harmonic sidecar
# ======================================================================================

def cmd_pack(args):
    lm = Inkling2LM(args.src)
    os.makedirs(args.out, exist_ok=True)
    E, D, I = lm.n_experts, lm.hidden_size, lm.inter_size
    n_layers = lm.n_layers

    # Gaussian codebooks for WHT-32 rotated experts (same fixed codebooks as Qwen4 BCQ!)
    cb_nf4 = P.NF4.astype(np.float32).tolist()
    cb_pv2 = C.gauss_codebook(16, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()
    cb_pv25 = C.gauss_codebook(32, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()
    cb_pv3 = C.gauss_codebook(64, 'cpu').numpy().astype(np.float16).astype(np.float32).tolist()

    trunk = {}
    tmeta = {}
    lmeta = []

    def add_raw_f32(name, arr_t):
        arr = np.ascontiguousarray(arr_t.detach().cpu().float().numpy(), dtype=np.float32)
        key = name.replace('.', '__')
        trunk[key] = arr
        tmeta[name] = {
            'file': 'trunk.safetensors', 'key': key,
            'codec': 'raw', 'codec_id': 0, 'dtype': 'F32',
            'shape': list(arr.shape), 'nbytes': int(arr.nbytes), 'rotate': False,
        }

    def torch_sign_words(K, seed):
        g = torch.Generator().manual_seed(int(seed))
        bits = torch.randint(0, 2, (K,), generator=g).numpy().astype(np.uint32)
        return np.bitwise_or.reduce(
            bits.reshape(K // 32, 32) << np.arange(32, dtype=np.uint32)[None, :], axis=1).astype(np.uint32)

    # Global raw F32 tensors
    add_raw_f32('embed_tokens.embed_norm.weight', lm.get(lm.pfx + 'embed_norm.weight'))
    add_raw_f32('norm.weight', lm.get(lm.pfx + 'norm.weight'))
    add_raw_f32('final_input.query', lm.get(lm.pfx + 'attn_res.output_query'))
    add_raw_f32('loop_res_query', lm.get(lm.pfx + 'middle_cycle_cross_pass_queries'))
    add_raw_f32('loop_kv_res_query', lm.get(lm.pfx + 'middle_cycle_cross_pass_kv_queries'))

    total_exp_bytes = 0
    for ip in range(n_layers):
        t0 = time.time()
        qd = torch.load(os.path.join(args.qdir, f'layer_{ip:02d}.pt'), map_location='cpu')
        st = torch.load(os.path.join(args.stats, f'layer_{ip:02d}.pt'), map_location='cpu')
        # Permute experts hot -> cold by P1 routing mass (match router rows & bias!)
        perm = torch.argsort(st['mass'], descending=True).tolist()
        raw_t = lm._layer_tensors(ip)
        is_swa = ip in lm.cfg.local_layer_ids

        # Raw F32 per-layer tensors (matching exact PreonStar Inkling-2 layout!)
        if is_swa:
            add_raw_f32(f'layers.{ip}.input_layernorm.weight', raw_t['input_layernorm.weight'])
            k_conv = raw_t['self_attn.k_proj.sconv.conv1d.weight'].squeeze(1)
            v_conv = raw_t['self_attn.v_proj.sconv.conv1d.weight'].squeeze(1)
        else:
            add_raw_f32(f'layers.{ip}.q_input_layernorm.weight', raw_t['q_input_layernorm.weight'])
            add_raw_f32(f'layers.{ip}.k_input_layernorm.weight', raw_t['k_input_layernorm.weight'])
            add_raw_f32(f'layers.{ip}.v_input_layernorm.weight', raw_t['v_input_layernorm.weight'])
            add_raw_f32(f'layers.{ip}.self_attn.k_proj.sconv.weight_proj.weight', raw_t['self_attn.k_proj.sconv.weight_proj.weight'])
            add_raw_f32(f'layers.{ip}.self_attn.v_proj.sconv.weight_proj.weight', raw_t['self_attn.v_proj.sconv.weight_proj.weight'])
            # Exact PreonStar/GGUF transform: flip(0).T -> [1024, 4]
            k_conv = raw_t['self_attn.k_proj.sconv.static_weight'].flip(0).T.contiguous()
            v_conv = raw_t['self_attn.v_proj.sconv.static_weight'].flip(0).T.contiguous()

        add_raw_f32(f'layers.{ip}.self_attn.k_proj.sconv.conv1d.weight', k_conv)
        add_raw_f32(f'layers.{ip}.self_attn.v_proj.sconv.conv1d.weight', v_conv)
        add_raw_f32(f'layers.{ip}.post_attention_convolution.conv1d.weight', raw_t['post_attention_convolution.conv1d.weight'].squeeze(1))
        add_raw_f32(f'layers.{ip}.post_mlp_convolution.conv1d.weight', raw_t['post_mlp_convolution.conv1d.weight'].squeeze(1))
        add_raw_f32(f'layers.{ip}.self_attn.q_proj.norm.scale', raw_t['self_attn.q_proj.norm.scale'])
        add_raw_f32(f'layers.{ip}.self_attn.relative_position_bias.norm.scale', raw_t['self_attn.relative_position_bias.norm.scale'])
        # Exact PreonStar/GGUF transform: rel_logits_proj.proj [16, 1024] -> .T [1024, 16]
        add_raw_f32(f'layers.{ip}.self_attn.relative_position_bias.proj', raw_t['self_attn.relative_position_bias.proj'].T.contiguous())
        add_raw_f32(f'layers.{ip}.self_attn.sink_proj.weight', raw_t['self_attn.sink_proj.weight'])
        if ip > 0:
            add_raw_f32(f'layers.{ip}.attention_input.query', raw_t['attention_input.query'])
        add_raw_f32(f'layers.{ip}.mlp_input.query', raw_t['mlp_input.query'])
        add_raw_f32(f'layers.{ip}.post_attention_layernorm.weight', raw_t['post_attention_layernorm.weight'])

        # Permuted router weight & bias
        perm_t = torch.tensor(perm, dtype=torch.long)
        add_raw_f32(f'layers.{ip}.mlp.gate.weight', raw_t['mlp.gate.weight'][perm_t])
        add_raw_f32(f'layers.{ip}.mlp.gate.e_score_correction_bias', raw_t['mlp.gate.e_score_correction_bias'][perm_t])

        # Loop controllers (raw F32, matches PreonStar inkling2_control_*)
        if lm.loop_start <= ip < lm.loop_end:
            for mname in ('q', 'k', 'v', 'mlp'):
                for wname in ('down_proj.weight', 'forget_gate_proj.weight', 'message_gate_proj.weight'):
                    sub = f'{mname}_message_gate.{wname}'
                    add_raw_f32(f'layers.{ip}.{sub}', raw_t[sub])

        # Quantized dense attention projections (q6r default for BC-250 decode speed, or q8r)
        for dn in DENSE_Q8R_NAMES:
            if args.dense_codec == 'q6r':
                w_dn = raw_t[dn].float()
                grps_dn = C.xcoal_groups(w_dn.shape[1], 'q6r')
                _, cd_t, sc_t = C.rtn(w_dn.unsqueeze(0), 'q6r', grps_dn)
                cd = cd_t[0].numpy()
                sc = sc_t[0].numpy()
            else:
                rec = qd['dense'][dn]
                cd = rec['codes'].numpy()
                sc = rec['scales'].numpy()
            blob_u32, hi_w, sc_w, lpr = P.pack_matrix_xcoal(cd, sc, args.dense_codec)
            blob_u8 = blob_u32.view(np.uint8)
            full_name = f'layers.{ip}.{dn}'
            key = full_name.replace('.', '__')
            trunk[key] = blob_u8
            tmeta[full_name] = {
                'file': 'trunk.safetensors', 'key': key,
                'codec': args.dense_codec, 'codec_id': P.CODEC_ID[args.dense_codec],
                'shape': [int(cd.shape[0]), int(cd.shape[1])],
                'hi_off_words': int(hi_w), 'sc_off_words': int(sc_w), 'lpr': int(lpr),
                'nbytes': int(blob_u8.nbytes), 'rotate': False, 'signs_key': '',
            }

        # WHT-32 sign masks for MoE gate_up (K=2304) and down (K=1152), matching bcq_codecs.signs (torch RNG)
        gu_seed = int(qd['gate_up']['seed'])
        dn_seed = int(qd['down']['seed'])
        gu_swords = torch_sign_words(D, gu_seed)
        dn_swords = torch_sign_words(I, dn_seed)
        gu_skey = f'signs__{gu_seed}__{D}'
        dn_skey = f'signs__{dn_seed}__{I}'
        trunk[gu_skey] = gu_swords
        trunk[dn_skey] = dn_swords

        # Pack experts_LL.safetensors (permuted hot -> cold)
        blobs = []
        et = np.zeros((E, 8), dtype=np.uint32)
        cur_w = 0
        for new_e, old_e in enumerate(perm):
            for pi, key in enumerate(('gate_up', 'down')):
                codec = qd[key]['codecs'][old_e]
                cd = qd[key]['codes'][old_e].numpy()
                sc = qd[key]['scales'][old_e].numpy()
                b_u32, hi_w, sc_w, lpr = P.pack_matrix_xcoal(cd, sc, codec, expert_scales=args.expert_scales)
                cid = P.CODEC_ID[codec] | (0x100 if args.expert_scales == 'u8' else 0)
                et[new_e, pi * 4 + 0] = cid
                et[new_e, pi * 4 + 1] = cur_w
                et[new_e, pi * 4 + 2] = hi_w
                et[new_e, pi * 4 + 3] = sc_w
                blobs.append(b_u32)
                cur_w += len(b_u32)
        layer_blob = np.concatenate(blobs).view(np.uint8)
        efile = f'experts_{ip:02d}.safetensors'
        save_st_numpy({'blob': layer_blob, 'expert_table': et}, os.path.join(args.out, efile))
        total_exp_bytes += int(layer_blob.nbytes)
        lmeta.append({
            'layer': ip, 'experts_file': efile, 'blob_bytes': int(layer_blob.nbytes),
            'gate_up': {'rotate': True, 'signs_key': gu_skey},
            'down': {'rotate': True, 'signs_key': dn_skey},
            'perm': perm,
        })
        log(f'P6 pack L{ip:02d}: {layer_blob.nbytes / 1048576:.1f} MiB ({time.time() - t0:.1f}s)')

    save_st_numpy(trunk, os.path.join(args.out, 'trunk.safetensors'))
    log(f'trunk.safetensors saved ({os.path.getsize(os.path.join(args.out, "trunk.safetensors")) / 1048576:.1f} MiB)')

    # Head: BF16 embed_tokens + q8r lm_head (or bucketed hot q8r + cold nf4b)
    head_tensors = {}
    emb_u16 = lm.embed_w.view(torch.uint16).numpy()
    head_tensors['embed_tokens_bf16'] = np.ascontiguousarray(emb_u16)
    tmeta['embed_tokens.weight'] = {
        'file': 'head.safetensors', 'key': 'embed_tokens_bf16',
        'codec': 'bf16_u16', 'codec_id': 0, 'shape': list(lm.embed_w.shape),
        'nbytes': int(emb_u16.nbytes), 'rotate': False, 'signs_key': '',
    }

    head_w = lm.head().cpu().float()
    V = head_w.shape[0]
    hb_meta = None
    if args.head_hot > 0 and args.head_hot < V:
        # Bucketed lm_head: top head_hot rows (aligned to 32) by token frequency in calib/eval -> q8r, rest -> rotated nf4b
        n_hot = (args.head_hot // 32) * 32
        freq = np.zeros(V, dtype=np.int64)
        corp_path = os.path.join(os.path.dirname(args.stats), 'corpus.pt')
        if os.path.isfile(corp_path):
            corp = torch.load(corp_path, map_location='cpu')
            for tk in ('calib', 'eval'):
                if tk in corp:
                    u, c = torch.unique(corp[tk], return_counts=True)
                    freq[u.numpy()] += c.numpy()
        # Keep special tokens (199998..200057) always hot!
        freq[199998:200058] += 10**9
        order = np.argsort(-freq, kind='stable').astype(np.uint32)
        hot_ids = order[:n_hot]
        cold_ids = order[n_hot:]
        perm = np.concatenate([hot_ids, cold_ids]).astype(np.uint32)

        # Hot q8r
        _, h_cd, h_sc = quant_dense_q8r(head_w[hot_ids])
        hb_u32, h_hi, h_scw, h_lpr = P.pack_matrix_xcoal(h_cd.numpy(), h_sc.numpy(), 'q8r')
        head_tensors['lm_head'] = hb_u32.view(np.uint8)
        tmeta['lm_head.weight'] = {
            'file': 'head.safetensors', 'key': 'lm_head',
            'codec': 'q8r', 'codec_id': P.CODEC_ID['q8r'], 'shape': [int(n_hot), D],
            'hi_off_words': h_hi, 'sc_off_words': h_scw, 'lpr': h_lpr,
            'nbytes': int(hb_u32.nbytes), 'rotate': False, 'signs_key': '',
        }
        # Cold rotated nf4b (WHT-32, LPR=8)
        c_seed = layer_seed(999, D)
        cs_vec, cs_words = P.make_signs(D, c_seed)
        c_skey = f'signs__{c_seed}__{D}'
        grp_nf4 = C.xcoal_groups(D, 'nf4b')
        s_rot = torch.from_numpy(cs_vec).cuda()
        c_codes, c_scales = [], []
        cw = head_w[cold_ids]
        for s0 in range(0, len(cold_ids), 8192):
            sub = cw[s0:s0 + 8192].cuda()
            wr = C.rot(sub, s_rot)
            _, cd, sc = C.rtn(wr.unsqueeze(0), 'nf4b', grp_nf4)
            c_codes.append(cd[0].cpu().numpy())
            c_scales.append(sc[0].cpu().numpy())
        c_cd = np.concatenate(c_codes, axis=0)
        c_sc = np.concatenate(c_scales, axis=0)
        cb_u32, c_hi, c_scw, c_lpr = P.pack_matrix_xcoal(c_cd, c_sc, 'nf4b')
        head_tensors['lm_head_cold'] = cb_u32.view(np.uint8)
        head_tensors['hb_perm'] = perm
        head_tensors[c_skey] = cs_words
        tmeta['lm_head_cold.weight'] = {
            'file': 'head.safetensors', 'key': 'lm_head_cold',
            'codec': 'nf4b', 'codec_id': P.CODEC_ID['nf4b'], 'shape': [int(V - n_hot), D],
            'hi_off_words': c_hi, 'sc_off_words': c_scw, 'lpr': c_lpr,
            'nbytes': int(cb_u32.nbytes), 'rotate': True, 'signs_key': c_skey,
        }
        hb_meta = {'n_hot': int(n_hot), 'cold': 'lm_head_cold.weight', 'perm_key': 'hb_perm'}
        log(f'head bucketed: {n_hot} hot q8r ({hb_u32.nbytes/1e6:.1f} MB) + {V - n_hot} cold nf4b ({cb_u32.nbytes/1e6:.1f} MB)')
    else:
        _, h_cd, h_sc = quant_dense_q8r(head_w)
        hb_u32, h_hi, h_scw, h_lpr = P.pack_matrix_xcoal(h_cd.numpy(), h_sc.numpy(), 'q8r')
        head_tensors['lm_head'] = hb_u32.view(np.uint8)
        tmeta['lm_head.weight'] = {
            'file': 'head.safetensors', 'key': 'lm_head',
            'codec': 'q8r', 'codec_id': P.CODEC_ID['q8r'], 'shape': [V, D],
            'hi_off_words': h_hi, 'sc_off_words': h_scw, 'lpr': h_lpr,
            'nbytes': int(hb_u32.nbytes), 'rotate': False, 'signs_key': '',
        }
        log(f'head full q8r: {hb_u32.nbytes/1e6:.1f} MB')

    save_st_numpy(head_tensors, os.path.join(args.out, 'head.safetensors'))

    for fn in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        sp = os.path.join(args.src, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(args.out, fn))

    chat_template_rel = None
    tpl_mode = 'none' if args.no_chat_template else (args.chat_template or 'auto')
    tpl_dst = os.path.join(args.out, 'chat_template.jinja')
    if tpl_mode.lower() in ('none', 'off', 'skip', 'false', '0'):
        if os.path.exists(tpl_dst):
            os.remove(tpl_dst)
        log('P6 chat_template.jinja: omitted (disabled)')
    elif tpl_mode.lower() == 'auto':
        src_tpl = os.path.join(args.src, 'chat_template.jinja')
        if os.path.isfile(src_tpl) and os.path.getsize(src_tpl) > 0:
            shutil.copy2(src_tpl, tpl_dst)
            chat_template_rel = 'chat_template.jinja'
            log(f'P6 chat_template.jinja: shipped from {src_tpl} ({os.path.getsize(tpl_dst)} bytes)')
        else:
            tc_path = os.path.join(args.src, 'tokenizer_config.json')
            extracted = None
            if os.path.isfile(tc_path):
                try:
                    tc_val = json.load(open(tc_path)).get('chat_template')
                    if isinstance(tc_val, str) and tc_val.strip():
                        extracted = tc_val
                except Exception:
                    extracted = None
            if extracted is not None:
                with open(tpl_dst, 'w', encoding='utf-8') as _tf:
                    _tf.write(extracted)
                chat_template_rel = 'chat_template.jinja'
                log(f'P6 chat_template.jinja: extracted from tokenizer_config.json ({os.path.getsize(tpl_dst)} bytes)')
            else:
                log('P6 chat_template.jinja: none (optional)')
    else:
        if not os.path.isfile(tpl_mode) or os.path.getsize(tpl_mode) == 0:
            raise SystemExit(f'--chat-template: missing or empty file: {tpl_mode}')
        shutil.copy2(tpl_mode, tpl_dst)
        chat_template_rel = 'chat_template.jinja'
        log(f'P6 chat_template.jinja: shipped from {tpl_mode} ({os.path.getsize(tpl_dst)} bytes)')

    manifest = {
        'format_version': 1,
        'arch': 'inkling2_loop',
        'layout': 'XCOAL',
        'scale_group_size': 128,
        'rot_block_size': 32,
        'n_layers': n_layers,
        'chat_template': chat_template_rel,
        'codebooks': {
            'nf4': cb_nf4,
            'cb_gate_up_pv2': cb_pv2, 'cb_gate_up_pv25': cb_pv25, 'cb_gate_up_pv3': cb_pv3,
            'cb_down_pv2': cb_pv2,    'cb_down_pv25': cb_pv25,    'cb_down_pv3': cb_pv3,
        },
        'tensors': tmeta,
        'layers': lmeta,
    }
    if hb_meta is not None:
        manifest['head_bucket'] = hb_meta
    json.dump(manifest, open(os.path.join(args.out, 'bcq.json'), 'w'), indent=2)

    if args.harmonic_dir and os.path.isdir(args.harmonic_dir):
        for fn in ('inkling2_harmonic_adapter.safetensors', 'inkling2_harmonic_adapter.json'):
            sp = os.path.join(args.harmonic_dir, fn)
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(args.out, fn))
        log(f'Bundled Adaptive-Harmonic sidecar from {args.harmonic_dir}')

    log(f'P6 pack DONE -> {args.out} (experts={total_exp_bytes / (1024**3):.2f} GiB)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--work', default='')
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

    p_a = sub.add_parser('alloc')
    p_a.add_argument('--bpw', type=float, default=3.85)
    p_a.add_argument('--ladder', default='pv3,nf4b,q6r')
    p_a.add_argument('--scales', default='fp16', choices=('fp16', 'u8'))
    p_a.add_argument('--lam', type=float, default=0.60)
    p_a.add_argument('--alpha', type=float, default=0.70)
    p_a.add_argument('--coda-boost', type=float, default=1.60)
    p_a.add_argument('--nvfp4-max-codec', default='')
    p_a.add_argument('--name', default='alloc_ink_q4q6')

    p_g = sub.add_parser('gptq')
    p_g.add_argument('--alloc', required=True)
    p_g.add_argument('--tag', default='v1')
    p_g.add_argument('--bs', type=int, default=2)
    p_g.add_argument('--chunk', type=int, default=16)
    p_g.add_argument('--force', action='store_true')
    p_g.add_argument('--eval-only', action='store_true')

    p_p = sub.add_parser('pack')
    p_p.add_argument('--qdir', required=True)
    p_p.add_argument('--stats', required=True)
    p_p.add_argument('--out', required=True)
    p_p.add_argument('--expert-scales', default='fp16', choices=('fp16', 'u8'))
    p_p.add_argument('--dense-codec', default='q6r', choices=('q6r', 'q8r'))
    p_p.add_argument('--head-hot', type=int, default=65536)
    p_p.add_argument('--harmonic-dir', default='')
    p_p.add_argument('--chat-template', default='auto',
                     help='Chat template to ship as chat_template.jinja: "auto", a .jinja path, or "none" (default: auto)')
    p_p.add_argument('--no-chat-template', action='store_true',
                     help='Do not ship chat_template.jinja (alias for --chat-template none)')

    args = ap.parse_args()
    {'corpus': cmd_corpus, 'stats': cmd_stats, 'alloc': cmd_alloc, 'gptq': cmd_gptq, 'pack': cmd_pack}[args.cmd](args)


if __name__ == '__main__':
    main()
