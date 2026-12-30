#!/usr/bin/env python3
"""bcq-quant: layer-major BCQ quantizer for HF MoE checkpoints (built for an RTX 3080 10 GB + 32 GB RAM).

One BF16 decoder layer lives on the GPU at a time; the residual streams of every calibration / eval
sequence live in RAM and are checkpointed after each layer, so a driver freeze costs one layer.

  corpus  build calib (128K-256K tok, mixed domains) and held-out eval token sets
  stats   P1: teacher pass -> ref_top64 (eval) + per-layer routing mass / E[x^2] / importance (calib)
  sense   P2: per tensor class, RTN only that class to its low codec, KLD on an eval subset -> recipe
  alloc   P3: knapsack over experts from P1 importance and the P0.3 codec error ratios
  gptq    P4: sequential GPTQ (student inputs), packed codes per layer, KLD vs ref_top64 at the end
  polish  P5: blockwise scale/codebook/norm tuning against the teacher streams, then KLD

Everything model-specific sits in RECIPE (name patterns -> codec, rotation) and in the HF modeling code.
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import zlib

import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcq_codecs as C  # noqa: E402
import bcq_personalize as P  # noqa: E402

PFX = 'model.language_model.'
# P0.3 relative weighted error per codec (rotated gate_up / unrotated down), used by alloc
RATIO = {'gate_up': {'pv2': 0.104, 'pv25': 0.054, 'nf4b': 0.0078},
         'down': {'pv2': 0.098, 'pv25': 0.051, 'nf4b': 0.0068}}
# pv3 from the held-out GPTQ sweep (bench/codec_sweep.py, L0+L3, 32 experts each): err/pv2 = 0.253 gu, 0.263 dn
RATIO['gate_up']['pv3'] = 0.253 * RATIO['gate_up']['pv2']
RATIO['down']['pv3'] = 0.263 * RATIO['down']['pv2']

# tensor name (inside a layer) -> (codec, rotate). First match wins. Experts come from allocation.json.
# Derived from P2 sensitivity (runs/p2_sense.json): shared_expert + attn -> q8r, gdn -> q6r, HC/router/ple -> q8r.
RECIPE = [
    (r'mlp\.experts\.gate_up_proj$', 'alloc', True),
    (r'mlp\.experts\.down_proj$', 'alloc', True),
    (r'mlp\.shared_expert\.(gate|up|down)_proj\.weight$', 'q8r', False),
    (r'self_attn\.(q|k|v|o)_proj\.weight$', 'q8r', False),
    (r'linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$', 'q6r', True),
    (r'(mlp\.gate\.weight|shared_expert_gate|in_proj_a|in_proj_b|hyper_connection|indexer|ple\.(key|value)_proj)', 'q8r', False),
]
CLASSES = {  # P2 sensitivity classes: pattern, low codec to try
    'none': (r'^$', 'nf4b'),   # control: nothing quantized, KLD must be ~0
    'experts_gate_up': (r'mlp\.experts\.gate_up_proj$', 'pv2'),
    'experts_down': (r'mlp\.experts\.down_proj$', 'pv2'),
    'attn': (r'self_attn\.(q|k|v|o)_proj\.weight$', 'nf4b'),
    'gdn': (r'linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$', 'nf4b'),
    'shared_expert': (r'mlp\.shared_expert\.(gate|up|down)_proj\.weight$', 'nf4b'),
    'router': (r'mlp\.gate\.weight$', 'nf4b'),
    'hc': (r'hyper_connection\..*weight$', 'nf4b'),
}


def load_recipe(path=None):
    if path is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recipes', 'qwen4_moe.json')
        if not os.path.exists(p):
            return RECIPE
        path = p
    d = json.load(open(path))
    return [(r[0], r[1], bool(r[2])) for r in d['rules']]


# Compute and stream dtype. bf16 compute is noisy here: batch composition alone moves each layer's output
# ~1% and the 40-layer result by KLD 0.06 (P2 control), so the teacher and every student run in fp32.
DT = getattr(torch, os.environ.get('BCQ_DTYPE', 'float32'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def recipe_of(name, recipe=RECIPE):
    for pat, codec, rotate in recipe:
        if re.search(pat, name):
            return codec, rotate
    return None, False


def layer_seed(L, K):
    return zlib.crc32(f'bcq-{L}-{K}'.encode())


# ======================================================================================
# model: HF modules on the meta device, one layer materialized at a time
# ======================================================================================

class MmapEmbedding(nn.Module):
    """Embedding lookup from a list of row shards kept on disk (page cache), output bf16 on the ids' device."""

    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.starts = np.cumsum([0] + [p.shape[0] for p in parts])
        self.register_buffer('weight', torch.empty(int(self.starts[-1]), parts[0].shape[1], device='meta'), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.parts[0].shape[1]), np.uint16)
        sh = np.searchsorted(self.starts, flat, side='right') - 1
        for s in np.unique(sh):
            m = sh == s
            r = flat[m] - self.starts[s]
            o = np.argsort(r)
            rows = np.empty((len(r), out.shape[1]), np.uint16)
            rows[o] = self.parts[s][r[o]]
            out[m] = rows
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*ids.shape, -1).to(ids.device).to(DT)


class LM:
    def __init__(self, src, dev='cuda'):
        from accelerate import init_empty_weights
        from safetensors import safe_open
        from transformers import AutoConfig
        if os.environ.get('BCQ_REF_KERNELS') == '1':  # pin the pre-install reference math for artifact parity
            sys.modules.setdefault('causal_conv1d', None)
            sys.modules.setdefault('fla', None)
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        self.M, self.safe_open = M, safe_open
        self.src, self.dev = src, dev
        cfg = AutoConfig.from_pretrained(src)
        self.cfg = getattr(cfg, 'text_config', cfg)
        self.cfg._attn_implementation = os.environ.get('BCQ_ATTN', 'sdpa')
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            self.model = M.Qwen4MoeTextModel(self.cfg)
        torch.set_default_dtype(torch.float32)
        self.map = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']
        self.files = {}
        self._lock = threading.Lock()
        self.n_layers = self.cfg.num_hidden_layers
        self.eos = self.cfg.eos_token_id if isinstance(self.cfg.eos_token_id, int) else self.cfg.eos_token_id[0]
        # small resident pieces
        self.embed = self.get(PFX + 'embed_tokens.weight', 'cpu')
        self.model.rotary_emb.to(dev)
        self._load_module(self.model.hyper_connection_mixer, PFX + 'hyper_connection_mixer.')
        self.lm_head = None

    def get(self, name, device):
        f = self.map[name]
        with self._lock:  # prefetch thread and main thread may touch the same shard handle
            if f not in self.files:
                self.files[f] = self.safe_open(f'{self.src}/{f}', 'pt', device='cpu')
            t = self.files[f].get_tensor(name)
        return t.to(device)

    def mmap(self, name):
        """numpy memmap (uint16 = bf16 bits) of one tensor in its safetensors file."""
        path = f'{self.src}/{self.map[name]}'
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            h = json.loads(f.read(n))[name]
        assert h['dtype'] == 'BF16'
        o0, o1 = h['data_offsets']
        return np.memmap(path, np.uint16, 'r', 8 + n + o0, tuple(h['shape']))

    def shape(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self.safe_open(f'{self.src}/{f}', 'pt', device='cpu')
        return self.files[f].get_slice(name).get_shape()

    def _load_module(self, mod, prefix, overrides=None):
        names = [k for k in self.map if k.startswith(prefix)]
        shards = sorted((n for n in names if re.search(r'\.shard_\d+\.weight$', n)),
                        key=lambda n: int(re.search(r'shard_(\d+)', n).group(1)))
        if shards:  # sharded lookup table (PLE n-gram, 38 GiB BF16): serve rows from mmap'd shard files
            mname = shards[0][len(prefix):].rsplit('.shard_', 1)[0]
            parent, _, attr = mname.rpartition('.')
            pm = mod.get_submodule(parent)
            setattr(pm, attr, MmapEmbedding([self.mmap(n) for n in shards]))
            names = [n for n in names if n not in shards]
        for n in names:
            sub = n[len(prefix):]
            mname, _, pname = sub.rpartition('.')
            m = mod.get_submodule(mname) if mname else mod
            if pname in m._buffers:
                m._buffers[pname] = self.get(n, self.dev)
                continue

            dev = 'cpu' if 'ngram_embedding' in sub else self.dev
            # cast on the CPU: a bf16 + fp32 pair of a 1 GiB expert tensor does not fit the 10 GB card
            t = overrides[sub] if overrides is not None and sub in overrides else self.get(n, 'cpu')
            t = t.to(dev, DT) if t.is_floating_point() else t.to(dev)
            m._parameters[pname] = nn.Parameter(t, requires_grad=False)
        for m in mod.modules():
            for b, v in list(m._buffers.items()):
                if v is not None and v.device.type != 'meta':
                    m._buffers[b] = v.to(self.dev)
        left = [n for n, p in mod.named_parameters() if p.device.type == 'meta']
        assert not left, f'parameters missing from the checkpoint: {left[:5]}'

    def save_layer_cpu(self, i):
        """CPU host copies of layer i's checkpoint tensors, in a form install_layer() can upload."""
        names = [k for k in self.map if k.startswith(f'{PFX}layers.{i}.')
                 and not re.search(r'\.shard_\d+\.weight$', k)]
        out = {}
        for n in names:
            t = self.get(n, 'cpu')
            out[n] = t.to(DT) if t.is_floating_point() else t
        return out

    def install_layer(self, i, host):
        """Build layer i from prefetched CPU tensors (same result as load_layer, without the blocking read/cast)."""
        layer = self.model.layers[i]
        prefix = f'{PFX}layers.{i}.'
        self._load_module(layer, prefix, overrides={k[len(prefix):]: v for k, v in host.items()})
        return layer

    def load_layer(self, i, overrides=None):
        layer = self.model.layers[i]
        self._load_module(layer, f'{PFX}layers.{i}.', overrides)
        return layer

    def unload_layer(self, i):
        for m in self.model.layers[i].modules():
            for p, v in list(m._parameters.items()):
                if v is not None:
                    m._parameters[p] = nn.Parameter(torch.empty(v.shape, dtype=v.dtype, device='meta'), requires_grad=False)
        torch.cuda.empty_cache()

    def head(self):
        if self.lm_head is None:
            self.lm_head = self.get('lm_head.weight', self.dev).to(DT)
        return self.lm_head

    # ---- streams ----
    def embed_ids(self, ids):
        e = F.embedding(ids, self.embed).to(self.dev).to(DT)
        return e.repeat(1, 1, self.cfg.hc_count)

    def run_layer(self, layer, h, ids):
        """h [B, L, hc*H] on GPU, ids [B, L] on GPU -> next h."""
        M = self.M
        B, L, _ = h.shape
        dummy = torch.empty(B, L, self.cfg.hidden_size, device=self.dev, dtype=DT)
        pos = torch.arange(L, device=self.dev).view(1, 1, -1).expand(3, B, -1)
        pe = self.model.rotary_emb(dummy, pos)
        mask_idx = M.create_compression_mask(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None)
        conv_mask = M.create_recurrent_attention_mask(config=self.cfg, inputs_embeds=dummy, attention_mask=None, cache=None)
        ple_ids = ids if conv_mask is None else torch.where(conv_mask.bool(), ids, self.eos)
        return layer(h, position_embeddings=pe, attention_mask=mask_idx, conv_mask=conv_mask, cache=None, ple_input_ids=ple_ids)

    def logits(self, h, head=None):
        x = self.model.hyper_connection_mixer(h)
        return F.linear(x, self.head() if head is None else head).float()


# ======================================================================================
# experts forward with a per-expert callback (stats / Hessians); same math as HF eager
# ======================================================================================

def patch_experts(layer, cb):
    ex = layer.mlp.experts

    def fwd(hidden, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
        tok_all = order // top_k_index.shape[1]
        kpos_all = order % top_k_index.shape[1]
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            tok, kp = tok_all[start:start + n], kpos_all[start:start + n]
            start += n
            x = hidden[tok]
            g, u = F.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
            a = ex.act_fn(g) * u
            w = top_k_weights[tok, kp]
            out.index_add_(0, tok, (F.linear(a, ex.down_proj[e]) * w[:, None]).to(out.dtype))
            if cb is not None:
                cb(e, x, a, w, tok)
        return out

    ex.forward = fwd
    return lambda: ex.__dict__.pop('forward', None)


def linear_hooks(layer, fn, select=lambda name: True):
    hs = []
    for name, m in layer.named_modules():
        if isinstance(m, nn.Linear) and select(name + '.weight'):
            hs.append(m.register_forward_pre_hook(lambda mod, inp, name=name: fn(name + '.weight', inp[0])))
    return lambda: [h.remove() for h in hs]


# ======================================================================================
# corpus
# ======================================================================================

def cmd_corpus(a):
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(os.path.join(a.src, 'tokenizer-compat'))  # same BPE vocab, no remote code
    eos = tok.convert_tokens_to_ids('<|endoftext|>')
    api = HfApi()
    rng = np.random.default_rng(0)

    def parquet(repo, prefix, col, n=4000):
        files = sorted(f for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith(prefix) and f.endswith('.parquet'))
        p = hf_hub_download(repo, files[0], repo_type='dataset', cache_dir=a.cache)
        t = pq.read_table(p, columns=[c for c in col] if isinstance(col, list) else [col])
        return t.slice(0, n).to_pylist()

    domains = {}
    txt = open(a.chat, encoding='utf-8', errors='replace').read()
    domains['chat_agent'] = [d.split('=====\n', 1)[-1] for d in txt.split('===== P36_IMATRIX_PROMPT')[1:]]
    code = []
    for path in a.code:
        code += [d for d in open(path, encoding='utf-8', errors='replace').read().split('\n===== FILE ') if len(d) > 400]
    domains['code'] = code
    domains['docs_local'] = [d for d in open(a.docs, encoding='utf-8', errors='replace').read().split('\n===== FILE ') if len(d) > 400]
    rows = parquet('open-r1/OpenR1-Math-220k', 'data/', ['problem', 'generations', 'solution'], 3000)
    reas = []
    for r in rows:
        gen = (r.get('generations') or [None])[0] or r.get('solution') or ''
        if '<think>' not in gen:
            gen = f'<think>\n{r.get("solution", "")}\n</think>\n\n{gen}'
        reas.append(f'<|im_start|>user\n{r["problem"]}<|im_end|>\n<|im_start|>assistant\n{gen}<|im_end|>\n')
    domains['reasoning'] = reas
    multi = []
    for lang in ('pt', 'es', 'zh', 'de', 'ja', 'fr'):
        multi += [r['text'] for r in parquet('wikimedia/wikipedia', f'20231101.{lang}/', 'text', 400) if len(r['text']) > 1500]
    domains['multilingual'] = multi
    domains['wiki_en'] = [r['text'] for r in parquet('wikimedia/wikipedia', '20231101.en/', 'text', 3000) if len(r['text']) > 2000]

    quota_c = dict(chat_agent=18, code=14, reasoning=10, multilingual=10, wiki_en=6, docs_local=6)
    quota_e = dict(chat_agent=8, code=7, reasoning=5, multilingual=5, wiki_en=4, docs_local=3)
    scale = a.calib_rows / sum(quota_c.values())

    def pack(docs, n_rows, L):
        out, cur = [], []
        for d in docs:
            cur += tok(d, add_special_tokens=False)['input_ids'] + [eos]
            while len(cur) >= L:
                out.append(cur[:L])
                cur = cur[L:]
                if len(out) == n_rows:
                    return out
        raise SystemExit(f'not enough text for {n_rows} rows of {L}')

    calib, evals, meta = [], [], {'calib': [], 'eval': []}
    for d, docs in domains.items():
        docs = list(docs)
        rng.shuffle(docs)
        half = len(docs) // 2  # first half calib, second half eval: disjoint documents
        nc = max(1, round(quota_c[d] * scale))
        calib += pack(docs[:half], nc, a.calib_len)
        evals += pack(docs[half:], quota_e[d], a.eval_len)
        meta['calib'] += [d] * nc
        meta['eval'] += [d] * quota_e[d]
        log(f'{d}: {len(docs)} docs -> calib {nc} x {a.calib_len}, eval {quota_e[d]} x {a.eval_len}')
    os.makedirs(a.out, exist_ok=True)
    torch.save({'calib': torch.tensor(calib), 'eval': torch.tensor(evals), 'meta': meta}, f'{a.out}/corpus.pt')
    log(f'corpus: calib {len(calib)} x {a.calib_len} = {len(calib) * a.calib_len} tok, eval {len(evals)} x {a.eval_len}')


# ======================================================================================
# layer-major driver with checkpoints
# ======================================================================================

class Streams:
    """Residual streams for named sets, in RAM (bf16), checkpointed per layer."""

    def __init__(self, ckdir, lm, ids, names):
        self.ckdir, self.lm, self.ids = ckdir, lm, ids
        os.makedirs(ckdir, exist_ok=True)
        st = f'{ckdir}/streams.pt'
        if os.path.exists(st):
            d = torch.load(st)
            self.h, self.next = d['h'], d['next']
            log(f'resume from layer {self.next}')
        else:
            self.h = {n: [lm.embed_ids(ids[s][b:b + 1]).cpu() for b in range(len(ids[s]))] for n, s in names.items()}
            self.next = 0

    def save(self, next_layer, h=None):
        self.next = next_layer
        tmp = f'{self.ckdir}/streams.tmp'
        torch.save({'h': self.h if h is None else h, 'next': next_layer}, tmp)
        os.replace(tmp, f'{self.ckdir}/streams.pt')


class Bg:
    """One background worker for crash-safe file writes and next-layer CPU prefetch.

    Saves are written to <path>.tmp and atomically renamed, so a crash leaves the old file (or nothing)
    and never a half-written checkpoint. The writer is serialized; a failed save is re-raised on the
    next wait()/submit(), before any later checkpoint or final summary is trusted.
    ponytail: only the save and the host read/cast run off-thread; CUDA calls stay on the main thread."""

    def __init__(self):
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._last = None

    def _write(self, path, obj=None, stream_fn=None):
        if stream_fn is not None:
            stream_fn()
        else:
            tmp = f'{path}.tmp'
            torch.save(obj, tmp)
            os.replace(tmp, path)

    def _chain(self, fn):
        prev = self._last

        def run():
            if prev is not None:
                prev.result()
            return fn()

        return self._pool.submit(run)

    def save(self, path, obj=None, stream_fn=None):
        # queue on the single worker: never blocks the caller, preserves order, propagates earlier failures
        self._last = self._chain(lambda: self._write(path, obj, stream_fn))

    def load(self, fn):
        return self._chain(fn)

    def flush(self):
        if self._last is not None:
            self._last.result()
            self._last = None

    def close(self):
        self.flush()
        self._pool.shutdown(wait=True)


def vram_ok(need_bytes):
    """True when CUDA free memory can take need_bytes and still leave the safety margin (configurable)."""
    if not torch.cuda.is_available():
        return False
    free, _ = torch.cuda.mem_get_info()
    margin = int(float(os.environ.get('BCQ_VRAM_MARGIN_GIB', '1.25')) * 2 ** 30)
    return free >= need_bytes + margin


def batches(lst, bs):
    for b in range(0, len(lst), bs):
        yield b, torch.cat(lst[b:b + bs], 0)


def advance(lm, layer, streams, name, ids, bs, keep=True, pre=None):
    """Run one layer over a whole set; replace the stream if keep. pre(b, n) runs before each batch."""
    out = []
    for b, h in batches(streams.h[name], bs):
        if pre is not None:
            pre(b, h.shape[0])
        y = lm.run_layer(layer, h.to(lm.dev), ids[b:b + h.shape[0]].to(lm.dev))
        out += list(y.cpu().split(1, 0))
    if keep:
        streams.h[name] = out
    return out


def kld_top64(logits, ref_lp, ref_id):
    """KL(teacher || student) over the teacher's top-64 plus one tail bucket. logits [N,V] f32."""
    ls = torch.log_softmax(logits, -1)
    q = ls.gather(-1, ref_id).exp()
    p = ref_lp.exp()
    pt, qt = (1 - p.sum(-1)).clamp_min(1e-10), (1 - q.sum(-1)).clamp_min(1e-10)
    kl = (p * (ref_lp - ls.gather(-1, ref_id))).sum(-1) + pt * (pt.log() - qt.log())
    top1 = (logits.argmax(-1) == ref_id[:, 0]).float()
    return kl, top1


def q8_head(lm):
    """lm_head -> q8r on the CPU (fp32 head + temporaries do not fit the 10 GB card); dequantized head on GPU."""
    lm.lm_head = None
    torch.cuda.empty_cache()
    Q, pk = quant_tensor(lm.get('lm_head.weight', 'cpu').to(DT)[None], 'q8r', False, -1)
    return Q.to(lm.dev), pk


def final_eval(lm, streams, ids_eval, ref, head=None, bs=4, meta_eval=None):
    kls, t1s = [], []
    for b, h in batches(streams.h['eval'], bs):
        for i in range(h.shape[0]):
            lg = lm.logits(h[i:i + 1].to(lm.dev), head)[0]
            r = b + i
            kl, t1 = kld_top64(lg, ref['lp'][r].to(lm.dev).float(), ref['id'][r].to(lm.dev).long())
            kls.append(kl.cpu())
            t1s.append(t1.cpu())
    kl, t1 = torch.stack(kls), torch.stack(t1s)
    res = {'kld_mean': kl.mean().item(), 'kld_p99': kl.flatten().quantile(0.99).item(),
           'top1_agree': t1.mean().item(), 'kld_per_row': kl.mean(1).tolist()}
    if meta_eval is not None and len(meta_eval) == len(kl):
        by_dom = {}
        for dom in dict.fromkeys(meta_eval):
            idx = [i for i, d in enumerate(meta_eval) if d == dom]
            by_dom[dom] = {'kld': kl[idx].mean().item(), 'top1': t1[idx].mean().item()}
        res['by_domain'] = by_dom
        non_chat = [i for i, d in enumerate(meta_eval) if d != 'chat_agent']
        if non_chat:
            res['kld_non_chat_prompt'] = kl[non_chat].mean().item()
            res['top1_non_chat_prompt'] = t1[non_chat].mean().item()
    return res


# ======================================================================================
# P1 stats
# ======================================================================================

def cmd_stats(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    S = Streams(f'{a.work}/ck_stats', lm, ids, {'calib': 'calib', 'eval': 'eval'})
    os.makedirs(f'{a.work}/stats', exist_ok=True)
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        layer = lm.load_layer(L)
        st = {'mass': torch.zeros(E, device=lm.dev, dtype=torch.float64), 'cnt': torch.zeros(E, device=lm.dev, dtype=torch.float64),
              'xgu': torch.zeros(E, Hd, device=lm.dev, dtype=torch.float64), 'xdn': torch.zeros(E, I, device=lm.dev, dtype=torch.float64)}
        lin = {}
        # per-domain routing mass (cal4a corpora carry per-token domain labels) for P3's domain-max term
        dom = corp.get('calib_dom')
        cur = {}
        if dom is not None:
            st['mass_d'] = torch.zeros(len(corp['meta']['domains']), E, device=lm.dev, dtype=torch.float64)

        def pre(b, n):
            if dom is not None:
                cur['dom'] = dom[b:b + n].reshape(-1).long().to(lm.dev)

        def ecb(e, x, act, w, tok):
            st['mass'][e] += w.double().sum()
            if dom is not None:
                st['mass_d'][:, e].index_add_(0, cur['dom'][tok], w.double())
            st['cnt'][e] += len(w)
            st['xgu'][e] += x.double().pow(2).sum(0)
            st['xdn'][e] += act.double().pow(2).sum(0)

        def lcb(name, x):
            x = x.reshape(-1, x.shape[-1]).double()
            s = lin.setdefault(name, [torch.zeros(x.shape[-1], device=x.device, dtype=torch.float64), 0])
            s[0] += x.pow(2).sum(0)
            s[1] += x.shape[0]

        un1, un2 = patch_experts(layer, ecb), linear_hooks(layer, lcb)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs, pre=pre)
        un1(), un2()
        with torch.no_grad():
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        # importance: sum_k E[x_k^2] * sum_r W[r,k]^2 per expert (unrotated basis, as P0.3 measured)
        ex = layer.mlp.experts
        n = st['cnt'].clamp_min(1)
        ex2 = (st['xgu'] / n[:, None]).float()
        imp_gu = torch.einsum('ek,erk->e', ex2, ex.gate_up_proj.float().pow(2))
        ex2d = (st['xdn'] / n[:, None]).float()
        imp_dn = torch.einsum('ek,erk->e', ex2d, ex.down_proj.float().pow(2))
        out = {k: v.float().cpu() for k, v in st.items()}
        out.update(imp_gu=imp_gu.cpu(), imp_dn=imp_dn.cpu(), lin={k: (v[0] / max(v[1], 1)).float().cpu() for k, v in lin.items()})
        torch.save(out, f'{a.work}/stats/layer{L:02d}.pt')
        lm.unload_layer(L)
        S.save(L + 1)
        top20 = torch.sort(st['cnt'], descending=True).values
        log(f'P1 layer {L}: {time.time() - t0:.0f}s, top20% experts take {top20[:E // 5].sum() / top20.sum():.3f} of selections')
    # teacher reference on eval
    if not os.path.exists(f'{a.work}/ref_top64.pt'):
        lps, idsr = [], []
        with torch.no_grad():
            for h in S.h['eval']:
                lg = lm.logits(h.to(lm.dev))[0]
                lp = torch.log_softmax(lg, -1)
                v, i = lp.topk(64, -1)
                lps.append(v.float().cpu())
                idsr.append(i.int().cpu())
        torch.save({'lp': torch.stack(lps), 'id': torch.stack(idsr)}, f'{a.work}/ref_top64.pt')
    log('P1 done')


# ======================================================================================
# quantization of one loaded layer (P2 RTN classes, P4 GPTQ)
# ======================================================================================

def codebooks_for(W, codec, rotate, dev, fit=False, seed=None):
    """V5-2B: --cb fit replaces the analytic N(0,1) codebook with one Lloyd-Max/k-means codebook fitted on this
    (layer, projection)'s own rotated weights. The rotation makes them roughly Gaussian, so the expected gain is
    small and concentrated where a layer's scale distribution departs from N(0,1); --cb gauss is the baseline."""
    if codec not in C.PV_K:
        return None
    k = C.PV_K[codec]
    if fit:
        sample = W[:min(32, W.shape[0])].float()
        if rotate:
            sample = C.rot(sample, C.signs(W.shape[-1], seed, dev))
        return C.fit_codebook(sample, k, dev, grp=C.xcoal_groups(W.shape[-1], codec))
    if rotate:
        return C.gauss_codebook(k, dev)
    return C.fit_codebook(W, k, dev, grp=C.xcoal_groups(W.shape[-1], codec))


GPTAQ = {'shift': 0.0, 'w': 0.0}   # ||alpha * (W dH) H^-1||_F and ||W||_F, reset per layer
QRONOS = {'norm_abs': 0.0, 'norm_rel': 0.0, 'rows': 0}  # Step 1.1 spherical retraction telemetry


def qronos_retract(W, Qhat, alpha=1.0, eps=1e-8):
    """Step 1.1 spherical norm retraction Pi_||w||(q) = ||w||_2 / ||q||_2 * q per row.

    W and Qhat are [..., R, K] in the original weight basis (or any shared basis); rows with a
    vanishing original norm keep |Qhat| without renormalizing, and rows with a vanishing quantized
    norm keep Qhat. alpha=0 is the identity; alpha in (0,1] blends the retracted direction.
    """
    Wf, Qf = W.float(), Qhat.float()
    wn = Wf.norm(dim=-1, keepdim=True)
    qn = Qf.norm(dim=-1, keepdim=True)
    safe = (wn > eps) & (qn > eps)
    scale = torch.where(safe, wn / qn.clamp_min(eps), torch.ones_like(qn))
    out = Qf * (1.0 - float(alpha)) + Qf * scale * float(alpha)
    if not torch.isfinite(out).all():
        return Qhat
    return out.to(Qhat.dtype)


def norm_stats(W, Qhat):
    """Residual | ||Qhat|| - ||W|| | row norms for the Step 1.1 gate/log."""
    Wf, Qf = W.float(), Qhat.float()
    wn = Wf.norm(dim=-1).flatten()
    qn = Qf.norm(dim=-1).flatten()
    absd = (qn - wn).abs()
    rel = absd / wn.clamp_min(1e-8)
    return {'norm_abs': absd.mean().item() if absd.numel() else 0.0,
            'norm_rel': rel.mean().item() if rel.numel() else 0.0,
            'rows': int(absd.numel())}


def gptaq_shift(W, H, Htq, damp, alpha, max_ratio=0.25, damp_floor=0.1):
    """GPTAQ target: the student only ever sees X_q, the teacher saw X_t, so the layer should minimize
    ||W_adj X_q - W X_t||_F^2 instead of ||W_hat X_q - W X_q||_F^2. In the H_qq inner product that is

        W_adj = W + alpha * (W dH) H_qq^-1,   dH = (X_t - X_q)^T X_q

    applied before the ordinary GPTQ loop, with H_qq damped exactly as C.gptq damps it (so a cold expert's
    prior shrinks the shift to 0 rather than shrinking W toward 0; dH is 0 for an expert with no drift).
    Batched over experts: W [E,R,K], H/Htq [E,K,K]; returns W_adj [E,R,K] float32.

    Two guards, both needed in the 2.2-2.6 bpw layers: the solve uses at least 10% damping (a nearly cold expert's
    H_qq is numerically singular - L35's pv3 gate_up group produced inf here and NaN'd the whole stream past it),
    and each expert's correction is clipped to max_ratio * ||W_e||_F, so the shift can never dominate the weight."""
    E, R, K = W.shape
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dmean = diag.mean(-1)
    lam = (torch.as_tensor(damp, device=W.device, dtype=W.dtype) * dmean).clamp_min(damp_floor * dmean)
    Hd = H + torch.diag_embed(lam[:, None].expand(E, K))
    M = torch.bmm(W, Htq)                                       # W dH            [E,R,K]
    S = torch.linalg.solve(Hd, M.transpose(1, 2)).transpose(1, 2)   # (W dH) H^-1, H symmetric
    S = torch.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    sn = S.flatten(1).norm(dim=1)
    wn = W.flatten(1).norm(dim=1).clamp_min(1e-12)
    sc = torch.clamp(max_ratio * wn / sn.clamp_min(1e-12), max=1.0)
    S = S * sc[:, None, None]
    GPTAQ['shift'] += (alpha * S).norm().item()
    GPTAQ['w'] += W.norm().item()
    return W + alpha * S


def quant_tensor(W3, codec, rotate, L, H=None, cb=None, damp=0.08,
                  Htq=None, alpha=0.0, qronos_retract_on=False, qronos_alpha=1.0,
                  cholesky_fp64=False, cholesky_fp64_device='cpu'):
    """W3 [E,R,K] (bf16, on GPU) -> (dequantized bf16 [E,R,K] in the original basis, packed dict).
    qronos_retract_on enables Step 1.1 spherical norm retraction on the dequantized rows against
    the original (or GPTAQ-shifted) target; the packed codec/format is unchanged."""
    E, R, K = W3.shape
    dev = W3.device
    s = C.signs(K, layer_seed(L, K), dev) if rotate else None
    grp = C.xcoal_groups(K, codec)
    out = torch.empty_like(W3)
    packed = {'codes': [], 'scales': []}
    bs = max(1, min(E, int(2 ** 31 // (R * K * 4 * 6 + K * K * 4 * 3))))
    damp_t = torch.as_tensor(damp, device=dev, dtype=torch.float32)
    for e0 in range(0, E, bs):
        W = W3[e0:e0 + bs].float()
        if rotate:
            W = C.rot(W, s)
        if H is None:
            Q, codes, sc = C.rtn(W, codec, grp, cb)
        else:
            Hb = H[e0:e0 + bs]
            if rotate:
                Hb = C.rot_hessian(Hb, s)
            db = damp_t if damp_t.ndim == 0 else damp_t[e0:e0 + bs]
            if Htq is not None and alpha:  # GPTAQ: pre-shift the target into the teacher's output space
                Hq = Htq[e0:e0 + bs]
                if rotate:
                    Hq = C.rot_hessian(Hq, s)
                W = gptaq_shift(W, Hb, Hq, db, alpha)
                assert torch.isfinite(W).all(), f'GPTAQ produced a non-finite weight at layer {L}'
            Q, codes, sc = C.gptq(W, Hb, codec, grp, cb, damp=db,
                                  cholesky_fp64=cholesky_fp64,
                                  cholesky_fp64_device=cholesky_fp64_device)
        Q_out = C.unrot(Q, s) if rotate else Q
        if qronos_retract_on:
            st = norm_stats(W, Q_out)
            QRONOS['norm_abs'] += st['norm_abs'] * st['rows']
            QRONOS['norm_rel'] += st['norm_rel'] * st['rows']
            QRONOS['rows'] += st['rows']
            Q_out = qronos_retract(W, Q_out, alpha=qronos_alpha)
        out[e0:e0 + bs] = Q_out.to(W3.dtype)
        packed['codes'].append(codes)
        packed['scales'].append(sc)
    # cat on-device, then one DtoH transfer per tensor instead of one per expert batch
    packed = {k: torch.cat(v).cpu() for k, v in packed.items()}
    packed['meta'] = {'codec': codec, 'rotate': rotate, 'seed': layer_seed(L, K) if rotate else None, 'shape': [E, R, K]}
    if cb is not None:
        packed['codebook'] = cb.half().cpu()
    return out, packed


def layer_tensors(layer):
    """name -> (module, pname, tensor) for every 2D+ weight in the layer."""
    out = {}
    for mname, m in layer.named_modules():
        for pname, p in m._parameters.items():
            if p is not None and p.dim() >= 2 and not isinstance(m, (nn.Conv1d, nn.Embedding)):
                out[(mname + '.' if mname else '') + pname] = (m, pname, p)
    return out


def set_param(m, pname, t):
    m.__dict__.pop(pname, None)   # polish binds plain tensors as attributes; they would shadow _parameters
    m._parameters[pname] = nn.Parameter(t, requires_grad=False)


# ======================================================================================
# P2 sense
# ======================================================================================

def cmd_sense(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    n = a.rows
    pick = list(range(0, len(corp['eval']), max(1, len(corp['eval']) // n)))[:n]
    ids = {'eval': corp['eval'][pick]}
    refs = {'lp': ref['lp'][pick], 'id': ref['id'][pick]}
    lm = LM(a.src)
    res_path = f'{a.work}/sense.json'
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cname, (pat, codec) in CLASSES.items():
        if cname in res:
            continue
        t0 = time.time()
        S = Streams(f'{a.work}/ck_sense_{cname}', lm, ids, {'eval': 'eval'})
        nbytes = 0
        for L in range(S.next, lm.n_layers):
            layer = lm.load_layer(L)
            with torch.no_grad():
                for name, (m, pname, p) in layer_tensors(layer).items():
                    if re.search(pat, name):
                        W3 = p if p.dim() == 3 else p[None]
                        rotate = recipe_of(name)[1] and W3.shape[-1] % 32 == 0
                        Q, _ = quant_tensor(W3, codec, rotate, L, cb=codebooks_for(W3, codec, rotate, lm.dev))
                        set_param(m, pname, Q.reshape(p.shape))
                        nbytes += p.numel() * (16 - C.BITS[codec]) / 8
                advance(lm, layer, S, 'eval', ids['eval'], a.bs)
            lm.unload_layer(L)
            S.save(L + 1)
        with torch.no_grad():
            r = final_eval(lm, S, ids['eval'], refs)
        del S
        lm.lm_head = None  # 2 GiB in fp32; reloaded by the next final_eval
        torch.cuda.empty_cache()
        res[cname] = {'codec': codec, 'kld': r['kld_mean'], 'top1': r['top1_agree'], 'bytes_saved_vs_bf16': nbytes}
        json.dump(res, open(res_path, 'w'), indent=1)
        log(f'P2 {cname} -> {codec}: KLD {r["kld_mean"]:.4f} top1 {r["top1_agree"]:.3f} ({time.time() - t0:.0f}s)')
    log('P2 done')


# ======================================================================================
# P3 alloc
# ======================================================================================

def _solve_alloc(items, ladder, ks, scales, bpw, n_layers, E, mixquant_tail, min_layer_bpw, max_low_frac, min_high_frac):
    """Run greedy knapsack (with optional MIXQUANT tail safeguard) over allocation items."""
    import heapq

    def bits(codec, proj):
        return C.bits_of(codec, ks[proj], scales)

    total_w = sum(it[4] for it in items)
    budget = bpw * total_w
    tier = [0] * len(items)
    used = sum(bits(ladder[0], it[2]) * it[4] for it in items)
    assert used <= budget, f'--bpw {bpw} is below the ladder floor {ladder[0]}'

    def gain(k):
        L, e, proj, share, n = items[k]
        c0, c1 = ladder[tier[k]], ladder[tier[k] + 1]
        d_rel = (RATIO[proj][c0] - RATIO[proj][c1]) / RATIO[proj]['pv2']
        return share * d_rel / ((bits(c1, proj) - bits(c0, proj)) * n)

    def upgrade_cost(k):
        c0, c1 = ladder[tier[k]], ladder[tier[k] + 1]
        return (bits(c1, items[k][2]) - bits(c0, items[k][2])) * items[k][4]

    layer_items = {L: [] for L in range(n_layers)}
    for k, it in enumerate(items):
        layer_items[it[0]].append(k)

    def layer_metrics(L):
        b = w = 0.0
        low = high = 0
        for k in layer_items[L]:
            c = ladder[tier[k]]
            b += bits(c, items[k][2]) * items[k][4]
            w += items[k][4]
            low += int(tier[k] == 0)
            high += int(tier[k] == len(ladder) - 1)
        return b / w, low, high

    safeguards = {'enabled': bool(mixquant_tail),
                  'min_layer_bpw': min_layer_bpw, 'max_low_frac': max_low_frac,
                  'min_high_frac': min_high_frac}
    if mixquant_tail:
        # MIXQUANT-style tail regularization: protect every layer from being left at the lowest tiers.
        n_experts_layer = 2 * E
        for L in range(n_layers):
            heap = [(-gain(k), k) for k in layer_items[L] if tier[k] + 1 < len(ladder)]
            heapq.heapify(heap)
            while heap:
                bpw_l, low, high = layer_metrics(L)
                ok = (bpw_l >= min_layer_bpw and
                      low <= int(max_low_frac * n_experts_layer) and
                      high >= int(math.ceil(min_high_frac * n_experts_layer)))
                if ok:
                    break
                _, k = heapq.heappop(heap)
                if tier[k] + 1 >= len(ladder):
                    continue
                cost = upgrade_cost(k)
                if used + cost <= budget:
                    used += cost
                    tier[k] += 1
                    if tier[k] + 1 < len(ladder):
                        heapq.heappush(heap, (-gain(k), k))
        safeguards['feasible'] = all(
            (layer_metrics(L)[0] >= min_layer_bpw - 1e-9 and
             layer_metrics(L)[1] <= int(max_low_frac * 2 * E) and
             layer_metrics(L)[2] >= int(math.ceil(min_high_frac * 2 * E)))
            for L in range(n_layers))
    # remaining budget: global greedy
    heap = [(-gain(k), k) for k in range(len(items)) if tier[k] + 1 < len(ladder)]
    heapq.heapify(heap)
    while heap:
        g, k = heapq.heappop(heap)
        if tier[k] + 1 >= len(ladder):
            continue
        cost = upgrade_cost(k)
        if used + cost > budget:
            continue
        used += cost
        tier[k] += 1
        if tier[k] + 1 < len(ladder):
            heapq.heappush(heap, (-gain(k), k))
    return tier, used, total_w, layer_items, layer_metrics, safeguards


def cmd_alloc(a):
    st_files = sorted(f for f in os.listdir(f'{a.work}/stats') if f.endswith('.pt'))
    st = [torch.load(f'{a.work}/stats/{f}', map_location='cpu') for f in st_files]
    n_layers = len(st)
    E = len(st[0]['mass'])
    # Optional live PreonStar --expert-profile personalization (Upgrade #2)
    profile_paths = P.parse_profile_paths(getattr(a, 'expert_profile', None))
    profile_bcq_json = getattr(a, 'profile_bcq_json', None)
    if profile_bcq_json and not profile_paths:
        raise SystemExit('--profile-bcq-json requires --expert-profile')
    profile = None
    sess_mass = None
    eff_alpha = None
    profile_alpha = float(getattr(a, 'profile_alpha', 0.5))
    reserve_floor = float(getattr(a, 'reserve_floor', 0.25))
    if profile_paths:
        eff_alpha = P.validate_blend_params(profile_alpha, reserve_floor)
        profile = P.load_expert_profile(profile_paths, n_layers, E)
        sess_mass = profile['mass']
        if profile_bcq_json:
            perms = P.load_expert_perms(profile_bcq_json, n_layers, E)
            sess_mass = P.unpermute_profile(sess_mass, perms)
    # Projection KLD weights from P2 sense.json (normalizes out cross-layer norm drift & gu/dn unit mismatch)
    proj_kld = {'gate_up': 0.3345, 'down': 0.2680}
    sense_path = f'{a.work}/sense.json'
    if os.path.exists(sense_path):
        sd = json.load(open(sense_path))
        if 'experts_gate_up' in sd and 'experts_down' in sd:
            proj_kld = {'gate_up': float(sd['experts_gate_up']['kld']),
                        'down': float(sd['experts_down']['kld'])}
    # Optional empirical diagonal H_out Fisher allocation (Upgrade #4)
    fisher_path = getattr(a, 'fisher_hout', None)
    fisher_data = None
    fisher_power = float(getattr(a, 'fisher_power', 1.0))
    fisher_norm = str(getattr(a, 'fisher_norm', 'p2'))
    fisher_eb_k0 = float(getattr(a, 'fisher_eb_k0', 0.0))
    if fisher_path:
        fisher_data = torch.load(fisher_path, map_location='cpu')
    Hd = int(st[0]['xgu'].shape[1]) if 'xgu' in st[0] else 2048
    I = int(st[0]['xdn'].shape[1]) if 'xdn' in st[0] else 512
    if Hd < C.G or I < C.G:
        Hd, I = 2048, 512
    nw_gu, nw_dn = (2 * I) * Hd, Hd * I
    items = []  # (layer, expert, proj, kld_share, n_weights)
    base_items = [] if profile is not None else None
    raw_items = []  # used only when fisher_norm == 'fisher' for global cross-layer/cross-proj normalization
    base_raw_items = [] if (profile is not None and fisher_data is not None and fisher_norm == 'fisher') else None
    casa_mult_all = []
    layers_blended = 0
    for L, s in enumerate(st):
        mass_gen = s['mass'].double()
        if a.lam is not None:
            # domain-max routing: an expert one domain leans on is not starved by pooled counts
            pd = s['mass_d'].double()
            pd = pd / pd.sum(1, keepdim=True).clamp_min(1e-30)  # p_{e,d}: routing share within domain d
            pd = pd[pd.sum(1) > 0]  # domains absent from the corpus do not vote
            mass_gen = (a.lam * pd.mean(0) + (1 - a.lam) * pd.amax(0)).pow(a.alpha)
        if profile is not None:
            mass, eff_alpha, applied = P.blend_routing_mass(
                mass_gen, sess_mass[L], profile_alpha=profile_alpha, reserve_floor=reserve_floor
            )
            layers_blended += int(applied)
        else:
            mass = mass_gen
        cnt = s['cnt'].double().clamp_min(1)[:, None]
        # CASA-inspired Kronecker-factored activation-aware sensitivity:
        # use the measured input/output activation second moments as diagonal Hessian factors.
        # A scalar proxy can mis-rank by sqrt(kappa(A) kappa(B)); weighting by that factor makes
        # experts with outlier input or output factors pay for higher codecs first.
        xgu = s['xgu'].double() / cnt   # E[x^2] hidden input factor [E,Hd]
        xdn = s['xdn'].double() / cnt   # E[a^2] down input/intermediate factor [E,I]
        fl = fisher_data['layers'][L] if fisher_data is not None else None
        for proj, key, nw, ain, bout in (('gate_up', 'imp_gu', nw_gu, xgu, xdn),
                                         ('down', 'imp_dn', nw_dn, xdn, xgu)):
            mult = None
            raw_b = None
            if fl is not None:
                f_suf = 'gu' if proj == 'gate_up' else 'dn'
                f_cnt = fl['cnt'].double()
                if a.lam is not None or profile is not None:
                    # Domain-max or personalized routing replaces raw routing frequency with `mass`, so use the
                    # cnt-free AND routing-weight-free conditional sensitivity (no double-counting).
                    sens = fl[f'sens_{f_suf}_unw'].double().clamp_min(0.0)
                    if fisher_eb_k0 > 0.0:
                        active = f_cnt > 0.0
                        if active.any():
                            mu = sens[active].mean()
                            sens = (f_cnt * sens + fisher_eb_k0 * mu) / (f_cnt + fisher_eb_k0).clamp_min(1e-30)
                    sp = sens.pow(fisher_power)
                    raw = mass * sp
                    if base_items is not None:
                        raw_b = mass_gen * sp
                else:
                    # Pooled mode: F_tot already embeds routing count (cnt) and squared routing
                    # weights (w^2) from exact empirical Fisher sum_{t in e} (dL/dy)^2 * row_e.
                    # Do NOT multiply by `mass` (would double/triple-count routing).
                    if fisher_eb_k0 > 0.0:
                        f_cond = fl[f'F_{f_suf}_cond'].double().clamp_min(0.0)
                        active = f_cnt > 0.0
                        if active.any():
                            mu = f_cond[active].mean()
                            f_cond = (f_cnt * f_cond + fisher_eb_k0 * mu) / (f_cnt + fisher_eb_k0).clamp_min(1e-30)
                        n_tok_f = float(max(fisher_data.get('meta', {}).get('n_tok', 1), 1))
                        f_tot = (f_cond * f_cnt) / n_tok_f
                    else:
                        f_tot = fl[f'F_{f_suf}'].double().clamp_min(0.0)
                    raw = f_tot.pow(fisher_power)
            else:
                imp = s[key].double()
                raw = mass * imp
                if getattr(a, 'casa', False):
                    k_in = (ain.amax(1) + 1e-12) / (ain.mean(1) + 1e-12)
                    k_out = (bout.amax(1) + 1e-12) / (bout.mean(1) + 1e-12)
                    mult = (k_in * k_out).sqrt().clamp(min=1.0, max=float(a.casa_max_kappa))
                    raw = raw * mult
                    casa_mult_all.append(mult)
                if base_items is not None:
                    raw_b = mass_gen * imp
                    if mult is not None:
                        raw_b = raw_b * mult
            if fl is not None and fisher_norm == 'fisher':
                for e in range(E):
                    raw_items.append((L, e, proj, float(raw[e]), nw))
                if base_raw_items is not None and raw_b is not None:
                    for e in range(E):
                        base_raw_items.append((L, e, proj, float(raw_b[e]), nw))
            else:
                denom = float(raw.sum().clamp_min(1e-30))
                for e in range(E):
                    share = (proj_kld[proj] / n_layers) * (float(raw[e]) / denom)
                    items.append((L, e, proj, share, nw))
                if base_items is not None and raw_b is not None:
                    denom_b = float(raw_b.sum().clamp_min(1e-30))
                    for e in range(E):
                        share_b = (proj_kld[proj] / n_layers) * (float(raw_b[e]) / denom_b)
                        base_items.append((L, e, proj, share_b, nw))
    if fisher_data is not None and fisher_norm == 'fisher':
        tot_raw = max(sum(r[3] for r in raw_items), 1e-30)
        tot_kld = sum(proj_kld.values())
        for L, e, proj, rv, nw in raw_items:
            items.append((L, e, proj, tot_kld * (rv / tot_raw), nw))
        if base_raw_items is not None:
            tot_raw_b = max(sum(r[3] for r in base_raw_items), 1e-30)
            for L, e, proj, rv, nw in base_raw_items:
                base_items.append((L, e, proj, tot_kld * (rv / tot_raw_b), nw))
    ladder = a.ladder.split(',')
    ks = {'gate_up': Hd, 'down': I}   # per-row input width: expert scales live inside those rows

    def bits(codec, proj):
        return C.bits_of(codec, ks[proj], a.scales)

    tier, used, total_w, layer_items, layer_metrics, safeguards = _solve_alloc(
        items, ladder, ks, a.scales, a.bpw, n_layers, E,
        getattr(a, 'mixquant_tail', False), a.min_layer_bpw, a.max_low_frac, a.min_high_frac
    )
    alloc = {str(L): {'gate_up': [ladder[0]] * E, 'down': [ladder[0]] * E} for L in range(n_layers)}
    gu_b = gu_w = dn_b = dn_w = early_b = early_w = late_b = late_w = 0.0
    layer_bpw = {}
    for k, (L, e, proj, _, nw) in enumerate(items):
        c = ladder[tier[k]]
        alloc[str(L)][proj][e] = c
        b = bits(c, proj) * nw
        if proj == 'gate_up':
            gu_b += b; gu_w += nw
        else:
            dn_b += b; dn_w += nw
        if L < n_layers // 2:
            early_b += b; early_w += nw
        else:
            late_b += b; late_w += nw
        layer_bpw[L] = layer_bpw.get(L, 0.0) + b
    layer_bpw = {L: sum(bits(ladder[tier[k]], items[k][2]) * items[k][4] for k in layer_items[L])
                    / max(sum(items[k][4] for k in layer_items[L]), 1)
                 for L in range(n_layers)}
    lm = [layer_bpw[L] for L in range(n_layers)]
    layer_metrics_out = {}
    for L in range(n_layers):
        bpw_l, low, high = layer_metrics(L)
        layer_metrics_out[str(L)] = {'bpw': round(bpw_l, 6), 'low_count': int(low), 'high_count': int(high),
                                     'n_experts_2proj': 2 * E}
    counts = {c: sum(1 for k in range(len(items)) if ladder[tier[k]] == c) for c in ladder}
    # allocator objective: predicted KLD share left, relative to all-pv2 (lower is better; compares recipes)
    pred = sum(items[k][3] * RATIO[items[k][2]][ladder[tier[k]]] / RATIO[items[k][2]]['pv2'] for k in range(len(items)))
    experts_bytes = int(used / 8.0)  # bits -> bytes
    resident_total = None; resident_gib = None; resident_ok = None
    if getattr(a, 'resident_base_json', None):
        m = json.load(open(a.resident_base_json))['budget_bytes']
        fixed = int(m['trunk']) + int(m['lm_head'])
        resident_total = experts_bytes + fixed
        resident_gib = resident_total / 2 ** 30
        resident_ok = resident_total < 12 * 2 ** 30
        assert resident_ok, f'resident_total {resident_total} >= 12 GiB ({resident_gib:.3f} GiB)'
    out = {'bpw_target': a.bpw, 'bpw_experts': used / total_w, 'counts': counts, 'ladder': ladder, 'pred_obj': pred,
           'scales': a.scales,
           'proj_kld': proj_kld, 'lam': a.lam, 'alpha': a.alpha,
           'sensitivity': ('fisher_hout' if fisher_data is not None
                           else ('casa' if getattr(a, 'casa', False) else 'scalar')),
           'casa_avg_mult': float(torch.cat(casa_mult_all).mean()) if casa_mult_all else None,
           'casa_max_mult': float(torch.cat(casa_mult_all).max()) if casa_mult_all else None,
           'safeguards': safeguards,
           'experts_bytes': experts_bytes,
           'resident_total_bytes': resident_total,
           'resident_gib': resident_gib,
           'resident_lt_12gib': resident_ok,
           'layer_metrics': layer_metrics_out,
           'summary': {'gu_bpw': gu_b / gu_w, 'dn_bpw': dn_b / dn_w,
                       'early_bpw': early_b / early_w, 'late_bpw': late_b / late_w,
                       'min_layer_bpw': min(lm), 'max_layer_bpw': max(lm)},
           'layers': alloc}
    if fisher_data is not None:
        out['fisher_hout_path'] = fisher_path
        out['fisher_power'] = fisher_power
        out['fisher_norm'] = fisher_norm
        out['fisher_eb_k0'] = fisher_eb_k0
        out['fisher_meta'] = fisher_data.get('meta')
    if profile is not None:
        base_tier, _, _, _, _, _ = _solve_alloc(
            base_items, ladder, ks, a.scales, a.bpw, n_layers, E,
            getattr(a, 'mixquant_tail', False), a.min_layer_bpw, a.max_low_frac, a.min_high_frac
        )
        shift_stats = P.summarize_alloc_shifts(items, ladder, base_tier, tier, sess_mass)
        out['personalization'] = {
            'profile_paths': profile['paths'],
            'profile_formats': profile['formats'],
            'profile_models': profile['models'],
            'profile_bcq_json': profile_bcq_json,
            'unpermuted': bool(profile_bcq_json),
            'alpha': profile_alpha,
            'reserve_floor': reserve_floor,
            'effective_alpha': eff_alpha,
            'general_weight': 1.0 - eff_alpha,
            'reserve_floor_capped': bool(profile_alpha > 1.0 - reserve_floor),
            'layers_with_profile_mass': layers_blended,
            'total_routed_tokens': profile['total_routed_tokens'],
            'mtp_layers_skipped': profile['mtp_skipped'],
            **shift_stats,
        }
    json.dump(out, open(f'{a.work}/{a.name}.json', 'w'))
    pers_msg = ''
    if profile is not None:
        ps = out['personalization']
        pers_msg = (f', personalized(eff_a={ps["effective_alpha"]:.2f}, floor={ps["reserve_floor"]:.2f}, '
                    f'shifted={ps["shifted_items"]}/{ps["total_items"]}'
                    f' [{ps["upgraded_items"]}+/{ps["downgraded_items"]}-], unperm={ps["unpermuted"]})')
    log(f'P3 {a.name}: experts {used / total_w:.3f} bpw (gu {gu_b / gu_w:.3f}, dn {dn_b / dn_w:.3f}, '
        f'early {early_b / early_w:.3f}, late {late_b / late_w:.3f}), {counts}, pred_obj {pred:.5f}'
        + pers_msg
        + (f', resident {resident_gib:.3f} GiB' if resident_gib is not None else ''))

# ======================================================================================
# P4 gptq
# ======================================================================================

def build_sink_weights(ids, special_ids=(), sink_pos=1, sink_weight=0.0):
    """Per-token Hessian weight [B, T] for SinkTokenPolicy (--exclude-sinks).

    Marks positions `t < sink_pos` and any token id in `special_ids` (BOS/EOS document
    boundaries) with `sink_weight` (0.0 = exclude completely, 0<w<1 = down-weight).
    """
    B, T = ids.shape
    is_sink = torch.zeros((B, T), dtype=torch.bool, device=ids.device)
    if sink_pos > 0:
        is_sink[:, :min(sink_pos, T)] = True
    for tid in special_ids:
        if tid is not None:
            is_sink |= (ids == int(tid))
    w = torch.ones((B, T), dtype=torch.float32, device=ids.device)
    w[is_sink] = float(sink_weight)
    return w


def _cfg_sink_ids(cfg):
    ids = []
    for attr in ('bos_token_id', 'eos_token_id'):
        v = getattr(cfg, attr, None)
        if isinstance(v, (list, tuple)):
            ids.extend(int(x) for x in v if x is not None)
        elif v is not None:
            ids.append(int(v))
    return tuple(sorted(set(ids)))


def cmd_gptq(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    alloc = json.load(open(f'{a.work}/{a.alloc}.json'))['layers']
    recipe = load_recipe(a.recipe)
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    tag = a.alloc + ('-teacher' if a.teacher_inputs else '') + (f'-{a.tag}' if a.tag else '')
    smap = {'calib': 'calib', 'eval': 'eval'}
    if a.gptaq_alpha or a.layer_mse:
        smap['teacher'] = 'calib'
    S = Streams(f'{a.work}/ck_gptq_{tag}', lm, ids, smap)
    if a.teacher_inputs:
        raise SystemExit('--teacher-inputs: not implemented yet (sequential is the default)')
    outdir = f'{a.work}/q_{tag}'
    os.makedirs(outdir, exist_ok=True)
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    eye_dn = torch.eye(I, device=lm.dev)
    lo, hi = (int(x) for x in a.layers.split(':')) if a.layers else (0, lm.n_layers)
    lo, hi = max(S.next, lo), min(hi, lm.n_layers)
    chol_fp64 = getattr(a, 'cholesky_fp64', False)
    chol_dev = getattr(a, 'cholesky_fp64_device', 'cpu')
    if chol_fp64:
        log(f'P4 {tag}: exact FP64 Cholesky enabled (device={chol_dev})')
    excl_sinks = getattr(a, 'exclude_sinks', False)
    sink_pos = int(getattr(a, 'sink_pos', 1))
    sink_weight = float(getattr(a, 'sink_weight', 0.0))
    sink_w_all = None
    if excl_sinks:
        assert 0.0 <= sink_weight < 1.0, f'--sink-weight must be in [0, 1), got {sink_weight}'
        sids = _cfg_sink_ids(lm.cfg)
        sink_w_all = build_sink_weights(ids['calib'], sids, sink_pos=sink_pos, sink_weight=sink_weight)
        n_sink = int((sink_w_all < 1.0).sum().item())
        log(f'P4 {tag}: SinkTokenPolicy enabled (pos<{sink_pos}, ids={sids}, w={sink_weight}, '
            f'sinks={n_sink}/{sink_w_all.numel()} = {100.0 * n_sink / max(sink_w_all.numel(), 1):.3f}%)')
    bg = Bg()
    nxt = bg.load(lambda: lm.save_layer_cpu(lo)) if lo < hi else None
    for L in range(lo, hi):
        t0 = time.time()
        layer = lm.install_layer(L, nxt.result()) if nxt is not None else lm.load_layer(L)
        if L + 1 < hi:
            nxt = bg.load(lambda L=L: lm.save_layer_cpu(L + 1))
        tens = layer_tensors(layer)
        al = alloc[str(L)]
        packed = {}
        newp = {}
        # ---- GPTAQ: the BF16 layer first, on the teacher stream, keeping X_t per batch (the drift reference) ----
        tch, to = [], None
        if a.gptaq_alpha or a.layer_mse:
            gate = layer.mlp.gate

            def cap_t(mod, inp):
                tch.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to('cpu', torch.float32))
            hkt = gate.register_forward_pre_hook(cap_t) if a.gptaq_alpha else None
            with torch.no_grad():
                to = advance(lm, layer, S, 'teacher', ids['calib'], a.bs)
            if hkt is not None:
                hkt.remove()
        # ---- single forward pass to collect trunk Hessians and expert inputs (8x fewer GDN/attn/PLE passes) ----
        trunk = {n: recipe_of(n, recipe) for n in tens if recipe_of(n, recipe)[0] in ('nf4b', 'q6r') and tens[n][2].dim() == 2}
        Hs = {}
        cur_sw = [None]

        def pre_sink(b, n):
            if sink_w_all is not None:
                cur_sw[0] = sink_w_all[b:b + n].reshape(-1)

        def lcb(name, x):
            if name in trunk:
                x = x.reshape(-1, x.shape[-1]).float()
                sw = cur_sw[0]
                if sw is not None and sw.shape[0] == x.shape[0]:
                    if sink_weight == 0.0:
                        x = x[sw.to(x.device) > 0]
                    else:
                        x = x * sw.to(x.device).sqrt()[:, None]
                Hs[name] = Hs.get(name, 0) + x.T @ x

        ex = layer.mlp.experts
        mlp_cache = []  # list of (hidden_cpu [N, Hd] fp32, topk_cpu [N, k] int16)
        orig_ex_fwd = ex.forward

        def cap_fwd(hidden, top_k_index, top_k_weights):
            mlp_cache.append((hidden.detach().cpu(), top_k_index.detach().to(torch.int16).cpu()))
            return orig_ex_fwd(hidden, top_k_index, top_k_weights)

        ex.forward = cap_fwd
        un2 = linear_hooks(layer, lcb, lambda n: n in trunk)
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs, keep=False, pre=pre_sink if sink_w_all is not None else None)
        un2()
        ex.__dict__.pop('forward', None)
        # Dynamic headroom: either keep captured MLP inputs on GPU across all chunks, or pinned host + async HtoD.
        ch = a.hchunk
        cache_bytes = sum(h.numel() * h.element_size() + k.numel() * k.element_size() for h, k in mlp_cache)
        chunk_bytes = ch * (Hd * Hd + I * I) * 4 * (2 if a.gptaq_alpha else 1)
        mlp_on_gpu = vram_ok(cache_bytes + chunk_bytes)
        if mlp_on_gpu:
            mlp_cache = [(h.to(lm.dev), k.to(lm.dev)) for h, k in mlp_cache]
        else:
            mlp_cache = [(h.pin_memory(), k.pin_memory()) for h, k in mlp_cache]
        log(f'P4 layer {L}: mlp_cache={"cuda" if mlp_on_gpu else "pinned"} '
            f'{cache_bytes / 2**30:.2f} GiB + chunk {chunk_bytes / 2**30:.2f} GiB')

        # ---- expert Hessians in chunks of experts (computed directly from cached MLP inputs) ----
        for e0 in range(0, E, ch):
            e1 = min(E, e0 + ch)
            Hgu = torch.zeros(e1 - e0, Hd, Hd, device=lm.dev)
            Hdn = torch.zeros(e1 - e0, I, I, device=lm.dev)
            dHgu = torch.zeros_like(Hgu) if a.gptaq_alpha else None
            dHdn = torch.zeros_like(Hdn) if a.gptaq_alpha else None
            cnt = torch.zeros(E)
            with torch.no_grad():
                for bi, (h_buf, topk_buf) in enumerate(mlp_cache):
                    if mlp_on_gpu:
                        h_gpu = h_buf
                        flat = topk_buf.to(dtype=torch.long).reshape(-1)
                    else:
                        h_gpu = h_buf.to(lm.dev, non_blocking=True)
                        flat = topk_buf.to(lm.dev, dtype=torch.long, non_blocking=True).reshape(-1)
                    sw_gpu = (sink_w_all[bi * a.bs:(bi + 1) * a.bs].reshape(-1).to(lm.dev)
                              if sink_w_all is not None else None)
                    h_t = tch[bi].to(lm.dev) if a.gptaq_alpha else None
                    order = torch.argsort(flat, stable=True)
                    counts = torch.bincount(flat, minlength=E).tolist()
                    tok_all = order // topk_buf.shape[1]
                    start = 0
                    for e, n_tok in enumerate(counts):
                        if n_tok == 0:
                            continue
                        tok = tok_all[start:start + n_tok]
                        if sw_gpu is not None:
                            tw = sw_gpu[tok]
                            if sink_weight == 0.0:
                                keep = tw > 0
                                tok = tok[keep]
                                eff_n = int(keep.sum().item())
                                tw = None
                            else:
                                eff_n = float(tw.sum().item())
                        else:
                            eff_n = n_tok
                            tw = None
                        cnt[e] += eff_n
                        if e0 <= e < e1 and len(tok) > 0:
                            xf = h_gpu[tok].float()
                            g, u = F.linear(xf, ex.gate_up_proj[e]).chunk(2, dim=-1)
                            af = (ex.act_fn(g) * u).float()
                            if tw is not None:
                                s_tw = tw.sqrt()[:, None]
                                xfw = xf * s_tw
                                afw = af * s_tw
                                Hgu[e - e0] += xfw.T @ xfw
                                Hdn[e - e0] += afw.T @ afw
                            else:
                                Hgu[e - e0] += xf.T @ xf
                                Hdn[e - e0] += af.T @ af
                            if a.gptaq_alpha:  # same expert, same tokens: only the drift differs
                                xt = h_t[tok].float()
                                g, u = F.linear(xt, ex.gate_up_proj[e]).chunk(2, dim=-1)
                                at = (ex.act_fn(g) * u).float()
                                if tw is not None:
                                    dHgu[e - e0] += ((xt - xf) * tw[:, None]).T @ xf
                                    dHdn[e - e0] += ((at - af) * tw[:, None]).T @ af
                                else:
                                    dHgu[e - e0] += (xt - xf).T @ xf
                                    dHdn[e - e0] += (at - af).T @ af
                        start += n_tok
                    del h_gpu
            # Cold-expert prior:
            # - Hgu shares the same input space across experts -> blend with chunk mean.
            # - Hdn has expert-private intermediate channels -> isotropic diagonal prior (avoid cross-expert channel mixing).
            n = cnt[e0:e1].to(lm.dev)
            w_prior = (a.prior - n).clamp_min(0)[:, None, None]
            mean_gu = Hgu.sum(0) / n.sum().clamp_min(1)
            Hgu += w_prior * mean_gu
            mean_dn_diag = torch.diagonal(Hdn, dim1=-2, dim2=-1).sum() / (I * n.sum().clamp_min(1))
            Hdn += w_prior * mean_dn_diag * eye_dn
            rot_gu = recipe_of('mlp.experts.gate_up_proj', recipe)[1]
            rot_dn = recipe_of('mlp.experts.down_proj', recipe)[1]
            for proj, Hx, rotate in (('gate_up', Hgu, rot_gu), ('down', Hdn, rot_dn)):
                Wall = getattr(ex, proj + '_proj')
                Kdim = Wall.shape[-1]
                Qall = newp.get(proj)
                if Qall is None:  # fp32 staging on CPU (does not fit the GPU alongside the originals); every row is overwritten below
                    Qall = newp[proj] = torch.empty_like(Wall, device='cpu')
                for codec in (*C.PV_K, 'nf4b'):
                    sel = [e for e in range(e0, e1) if al[proj][e] == codec]
                    if not sel:
                        continue
                    si = torch.tensor(sel, device=lm.dev)
                    W3 = Wall[si]
                    key = f'cb_{proj}_{codec}'
                    if key not in packed:
                        packed[key] = codebooks_for(Wall, codec, rotate, lm.dev,
                                                    fit=(a.cb == 'fit'), seed=layer_seed(L, Kdim))
                    cb = packed[key]
                    # Adaptive per-expert damping prevents rank-deficient cold/med experts from overfitting H (2.2x blowup at damp=0.01)
                    n_sel = cnt[sel].to(lm.dev)
                    damp_sel = (0.08 + 2.0 * Kdim / (n_sel + Kdim)).clamp(0.08, 1.0)
                    Htq = None
                    if a.gptaq_alpha:
                        Htq = (dHgu if proj == 'gate_up' else dHdn)[si - e0]
                    with torch.no_grad():
                        Q, pk = quant_tensor(W3, codec, rotate, L, H=Hx[si - e0], cb=cb, damp=damp_sel,
                                             Htq=Htq, alpha=a.gptaq_alpha,
                                             qronos_retract_on=getattr(a, 'qronos_retract', False),
                                             qronos_alpha=getattr(a, 'qronos_alpha', 1.0),
                                             cholesky_fp64=chol_fp64,
                                             cholesky_fp64_device=chol_dev)
                    Qall[sel] = Q.cpu()
                    if a.scales == 'u8':      # V5-2A: fp16 group scales -> fp16 row super-scale + u8 group scale
                        pk['scales'] = C.u8_scales(pk['scales'])
                    packed[f'experts.{proj}.{codec}.{e0}'] = dict(pk, experts=sel)
            del Hgu, Hdn, Wall, dHgu, dHdn
        del mlp_cache, tch
        # ---- trunk ----
        with torch.no_grad():
            for name, (m, pname, p) in tens.items():
                codec, rotate = recipe_of(name, recipe)
                if codec in (None, 'alloc'):
                    continue
                rotate = rotate and p.shape[-1] % 32 == 0
                H = Hs.get(name)
                Q, pk = quant_tensor(p[None], codec, rotate, L, H=None if H is None else H[None],
                                     cb=None,
                                     qronos_retract_on=getattr(a, 'qronos_retract', False),
                                     qronos_alpha=getattr(a, 'qronos_alpha', 1.0),
                                     cholesky_fp64=chol_fp64,
                                     cholesky_fp64_device=chol_dev)
                if a.scales == 'u8':
                    pk['scales'] = C.u8_scales(pk['scales'])
                packed[name] = pk
                newp[name] = (m, pname, Q[0])
        # ---- swap in the quantized weights, advance the student streams ----
        ex = layer.mlp.experts
        tens = None  # drop references to the original expert weights before uploading the quantized ones
        for proj in ('gate_up', 'down'):
            ex._parameters[proj + '_proj'] = None
            torch.cuda.empty_cache()
            set_param(ex, proj + '_proj', newp.pop(proj).to(lm.dev))
        for name, (m, pname, Q) in newp.items():
            set_param(m, pname, Q)
        with torch.no_grad():
            so = advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        extra = ''
        if getattr(a, 'qronos_retract', False) and QRONOS['rows']:
            extra += (f' qronos norm_abs {QRONOS["norm_abs"] / QRONOS["rows"]:.3e}'
                      f' norm_rel {QRONOS["norm_rel"] / QRONOS["rows"]:.3e} rows {QRONOS["rows"]}')
            QRONOS['norm_abs'] = QRONOS['norm_rel'] = 0.0
            QRONOS['rows'] = 0
        if to is not None:  # how far the quantized layer's output drifted from the teacher's own output
            num = sum((a1 - b1).pow(2).sum().item() for a1, b1 in zip(so, to))
            den = sum(b1.pow(2).sum().item() for b1 in to)
            extra = (f' layer_mse {num / max(den, 1e-30):.6f} (alpha {a.gptaq_alpha:g})'
                     f' shift/W {GPTAQ["shift"] / max(GPTAQ["w"], 1e-30):.5f}')
            del so, to
        GPTAQ['shift'] = GPTAQ['w'] = 0.0
        bg.save(f'{outdir}/layer{L:02d}.pt', packed)
        lm.unload_layer(L)
        stream_snap = {k: list(v) for k, v in S.h.items()}
        bg.save(f'{S.ckdir}/streams.pt', stream_fn=lambda L=L, snap=stream_snap: S.save(L + 1, snap))  # bind now: runs on the bg thread after L advances
        log(f'P4 {tag} layer {L}: {time.time() - t0:.0f}s{extra}')
    bg.flush()
    bg.close()
    if a.skip_eval:
        log(f'P4 {tag}: skipped head + final_eval')
        return
    # head: q8r RTN
    with torch.no_grad():
        Hq, pk = q8_head(lm)
        torch.save({'lm_head': pk}, f'{outdir}/head.pt')
        r = final_eval(lm, S, ids['eval'], ref, head=Hq[0], meta_eval=corp.get('meta', {}).get('eval'))
    r['alloc'] = a.alloc
    json.dump(r, open(f'{outdir}/kld.json', 'w'), indent=1)
    nc = f' non_chat_kld {r["kld_non_chat_prompt"]:.4f}' if 'kld_non_chat_prompt' in r else ''
    log(f'P4 {tag}: KLD {r["kld_mean"]:.4f}{nc} p99 {r["kld_p99"]:.3f} top1 {r["top1_agree"]:.3f}')


# ======================================================================================
# P5 polish: blockwise, trainable scales / codebooks / nf4 levels / norms, codes frozen
# ======================================================================================

class _Lookup(torch.autograd.Function):
    """cb[codes] (cb [K, m]) with bincount backward: atomic scatter-add is 45% of polish CUDA time
    (2M gathers into 16x2 / 16 centroids). bincount is deterministic; grads differ only in fp32 sum order.
    ponytail: bincount accepts one weight vector, so it loops m columns; add a segmented reduction if m grows."""

    @staticmethod
    def forward(ctx, cb, codes):
        ctx.save_for_backward(codes)
        ctx.cb = cb
        return cb[codes]

    @staticmethod
    def backward(ctx, g):
        (codes,) = ctx.saved_tensors
        flat, K = codes.reshape(-1), ctx.cb.shape[0]
        if ctx.cb.dim() == 1:  # nf4b levels: g has codes' shape
            gc = torch.bincount(flat, weights=g.float().reshape(-1), minlength=K)
        else:  # pair-VQ codebook [K, m]: one weight vector per centroid component
            gf = g.float().reshape(-1, ctx.cb.shape[-1])
            gc = torch.stack([torch.bincount(flat, weights=gf[:, j], minlength=K) for j in range(ctx.cb.shape[-1])], dim=-1)
        return gc.to(ctx.cb.dtype), None


def _lookup(cb, codes):
    return _Lookup.apply(cb, codes) if torch.is_grad_enabled() else cb[codes]


class QT(nn.Module):
    """Differentiable dequantizer for one packed entry: codes [n,R,K or K/2], scales [n,R,ng]."""

    def __init__(self, pk, dev, cb_param=None, trainable=True):
        super().__init__()
        m = pk['meta']
        self.codec, self.rotate, self.shape = m['codec'], m['rotate'], m['shape']
        K = self.shape[-1]
        self.register_buffer('codes', pk['codes'].to(dev))  # uint8; widened per slice in forward
        self.register_buffer('s0', pk['scales'].to(dev).float())
        self.register_buffer('grp', C.xcoal_groups(K, self.codec).to(dev))
        self.register_buffer('sg', C.signs(K, m['seed'], dev) if self.rotate else torch.ones(K, device=dev))
        self.theta = nn.Parameter(torch.zeros_like(self.s0), requires_grad=trainable)
        self.cb = cb_param
        if self.codec == 'nf4b':
            lv0 = pk['levels'].to(dev).float() if 'levels' in pk else C.NF4.to(dev).clone()
            self.register_buffer('lv0', lv0.clone())
            self.lv = nn.Parameter(lv0, requires_grad=trainable)

    def forward(self, idx=None, fp16_round=False):
        codes = (self.codes if idx is None else self.codes[idx:idx + 1]).long()
        s = (self.s0 * self.theta.exp()) if idx is None else (self.s0[idx:idx + 1] * self.theta[idx:idx + 1].exp())
        if fp16_round:
            s = s.half().float()
        sk = s[..., self.grp]
        if self.codec in C.PV_K:
            cb = self.cb.half().float() if fp16_round else self.cb
            v = _lookup(cb, codes).flatten(-2)
        elif self.codec == 'nf4b':
            lv = self.lv.half().float() if fp16_round else self.lv
            v = _lookup(lv, codes)
        elif self.codec == 'q6r':
            v = (codes - 32).float()
        else:
            v = (codes - 128).float()
        W = v * sk
        return C.unrot(W, self.sg) if self.rotate else W


def cmd_polish(a):
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    qdir = f'{a.work}/q_{a.qdir or a.alloc}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    S = Streams(f'{a.work}/ck_{a.tag}_{a.qdir or a.alloc}', lm, ids, {'calib': 'calib', 'eval': 'eval', 'teacher': 'calib'})
    n_calib = len(ids['calib'])
    val_step = max(1, n_calib // max(1, a.val_rows))
    val_rows = list(range(0, n_calib, val_step))[:a.val_rows] if a.val_rows > 0 else []
    val_set = set(val_rows)
    train_rows = [i for i in range(n_calib) if i not in val_set][:a.rows]
    kept = 0
    lo, hi = (int(x) for x in a.layers.split(':')) if a.layers else (0, lm.n_layers)
    lo, hi = max(S.next, lo), min(hi, lm.n_layers)
    bg = Bg()
    nxt = bg.load(lambda: lm.save_layer_cpu(lo)) if lo < hi else None
    for L in range(lo, hi):
        t0 = time.time()
        layer = lm.install_layer(L, nxt.result()) if nxt is not None else lm.load_layer(L)
        if L + 1 < hi:
            nxt = bg.load(lambda L=L: lm.save_layer_cpu(L + 1))
        with torch.no_grad():
            tgt = advance(lm, layer, S, 'teacher', ids['calib'], a.bs)   # teacher stream moves on unquantized
        for proj in ('gate_up_proj', 'down_proj'):  # experts run from QT below; free the 3 GiB fp32 originals
            layer.mlp.experts._parameters[proj] = None
        torch.cuda.empty_cache()
        pk = bg.load(lambda L=L: torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu')).result()
        tens = layer_tensors(layer)
        cb_params, mods = [], nn.ModuleDict()
        cbs = {}
        for k, v in pk.items():
            if k.startswith('cb_') and v is not None:
                cbs[k] = nn.Parameter(v.to(lm.dev).float())
                cb_params.append(cbs[k])
        # trunk tensors: freeze high-precision q8r/q6r (training their scales at 1e-3 degrades MSE 3-5x!)
        trunk = {}
        for name, p in pk.items():
            if name.startswith(('cb_', 'experts.')):
                continue
            codec = p['meta']['codec']
            if codec in ('q8r', 'q6r'):
                with torch.no_grad():
                    m, pname, orig = tens[name]
                    set_param(m, pname, QT(p, lm.dev, trainable=False)()[0].reshape(orig.shape).to(orig.dtype))
                continue
            q = QT(p, lm.dev, trainable=True)
            mods[name.replace('.', '__')] = q
            trunk[name] = q
        # experts: expert -> (QT entry, row)
        emap = {'gate_up': {}, 'down': {}}
        for k, p in pk.items():
            if not k.startswith('experts.'):
                continue
            _, proj, codec, _ = k.split('.')
            q = QT(p, lm.dev, cbs.get(f'cb_{proj}_{codec}'), trainable=True)
            mods[k.replace('.', '__')] = q
            for r, e in enumerate(p['experts']):
                emap[proj][e] = (q, r)
        norms = [p for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n]
        orig_norms = [p.detach().clone() for p in norms]
        for p in norms:
            p.requires_grad_(True)
        # Note: GPTQ codes stay frozen (naive RTN re-assignment destroys GPTQ's 3-5x error compensation).
        opt = torch.optim.Adam([
            {'params': [q.theta for q in mods.values() if q.theta.requires_grad], 'lr': a.lr},
            {'params': [q.lv for q in mods.values() if hasattr(q, 'lv') and q.lv.requires_grad] + cb_params, 'lr': a.lr * 0.3},
            {'params': norms, 'lr': a.lr * 0.1},
        ])
        total_steps = max(1, a.epochs * math.ceil(len(train_rows) / a.bs_train))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=a.lr * 0.05)
        all_train_params = [p for g in opt.param_groups for p in g['params']]
        ex = layer.mlp.experts
        fp16_eval = [False]

        def fwd(hidden, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden)
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
            tok_all, kp_all = order // top_k_index.shape[1], order % top_k_index.shape[1]
            st = 0
            r16 = fp16_eval[0]
            for e, n in enumerate(counts):
                if n == 0:
                    continue
                tok, kp = tok_all[st:st + n], kp_all[st:st + n]
                st += n
                qg, rg = emap['gate_up'][e]
                qd, rd = emap['down'][e]

                def one(xs, qg=qg, rg=rg, qd=qd, rd=rd, r16=r16):
                    g, u = F.linear(xs, qg(rg, fp16_round=r16)[0].to(xs.dtype)).chunk(2, dim=-1)
                    return F.linear(ex.act_fn(g) * u, qd(rd, fp16_round=r16)[0].to(xs.dtype))

                # recompute the decoded expert in backward: keeping 256 decoded fp32 experts does not fit
                y = torch.utils.checkpoint.checkpoint(one, hidden[tok], use_reentrant=False) if torch.is_grad_enabled() \
                    else one(hidden[tok])
                y = y * top_k_weights[tok, kp][:, None]
                out = out.index_add(0, tok, y.to(out.dtype))
            return out

        ex.forward = fwd

        def bind(r16=False):
            for name, q in trunk.items():
                m, pname, p = tens[name]
                W = q(fp16_round=r16)[0].reshape(p.shape).to(p.dtype)
                m._parameters.pop(pname, None)
                setattr(m, pname, W)

        def eval_val():
            fp16_eval[0] = True
            num, den = 0.0, 0.0
            with torch.no_grad():
                bind(r16=True)
                for b in range(0, len(val_rows), a.bs):
                    sel = val_rows[b:b + a.bs]
                    x, y, ix = prep_batch(sel)
                    out = lm.run_layer(layer, x, ix)
                    num += (out.float() - y.float()).pow(2).sum().item()
                    den += y.float().pow(2).sum().item()
            fp16_eval[0] = False
            return num / max(den, 1e-30)

        # Prefix slices are identical across val and all train epochs: build once, then pin or keep on GPU
        # according to live free-VRAM headroom (multi-epoch safe).
        rows = val_rows + train_rows
        h_src = {i: S.h['calib'][i][:, :a.seq].contiguous() for i in rows}
        t_src = {i: tgt[i][:, :a.seq].contiguous() for i in rows}
        id_src = {i: ids['calib'][i][:a.seq].contiguous() for i in rows}
        cache_bytes = sum(t.numel() * t.element_size() for d in (h_src, t_src, id_src) for t in d.values())
        cache_on_gpu = vram_ok(cache_bytes)
        if cache_on_gpu:
            h_pre = {i: t.to(lm.dev) for i, t in h_src.items()}
            t_pre = {i: t.to(lm.dev) for i, t in t_src.items()}
            id_pre = {i: t.to(lm.dev) for i, t in id_src.items()}
        else:
            h_pre = {i: t.pin_memory() for i, t in h_src.items()}
            t_pre = {i: t.pin_memory() for i, t in t_src.items()}
            id_pre = {i: t.pin_memory() for i, t in id_src.items()}
        del h_src, t_src, id_src
        log(f'P5 layer {L}: prefix_cache={"cuda" if cache_on_gpu else "pinned"} {cache_bytes / 2**30:.2f} GiB')

        def prep_batch(sel):
            if cache_on_gpu:
                return (torch.cat([h_pre[i] for i in sel]),
                        torch.cat([t_pre[i] for i in sel]),
                        torch.cat([id_pre[i] for i in sel]))
            # pinned host -> device per row, then cat on GPU; same values as CPU cat + blocking copy
            return (torch.cat([h_pre[i].to(lm.dev, non_blocking=True) for i in sel]),
                    torch.cat([t_pre[i].to(lm.dev, non_blocking=True) for i in sel]),
                    torch.cat([id_pre[i].to(lm.dev, non_blocking=True) for i in sel]))

        val_before = eval_val()
        for ep in range(a.epochs):
            perm = torch.randperm(len(train_rows)).tolist()
            tot = 0.0
            for b in range(0, len(perm), a.bs_train):
                sel = [train_rows[i] for i in perm[b:b + a.bs_train]]
                # causal model: a prefix's outputs equal the full run's, so train on a.seq-token prefixes
                x, y, ix = prep_batch(sel)
                bind(r16=False)
                out = lm.run_layer(layer, x, ix)
                loss = (out.float() - y.float()).pow(2).mean() / y.float().pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(sel)
            log(f'P5 layer {L} epoch {ep}: train rel mse {tot / len(train_rows):.5f}')

        val_after = eval_val()
        keep = val_after < val_before
        if keep:
            kept += 1
        else:
            # rollback to exact P4 weights for this layer
            with torch.no_grad():
                for q in mods.values():
                    q.theta.zero_()
                    if hasattr(q, 'lv'):
                        q.lv.copy_(q.lv0)
                for k, p in cbs.items():
                    p.copy_(pk[k].to(lm.dev).float())
                for p, o in zip(norms, orig_norms):
                    p.copy_(o)

        # freeze with fp16-rounded scales/codebooks so student streams match the saved checkpoint exactly
        fp16_eval[0] = True
        with torch.no_grad():
            bind(r16=True)
            for name, q in trunk.items():
                m, pname, p = tens[name]
                set_param(m, pname, getattr(m, pname).detach())
            for p in norms:
                p.requires_grad_(False)
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
            newpk = {}
            for k, v in pk.items():
                if k.startswith('cb_'):
                    newpk[k] = None if v is None else cbs[k].detach().half().cpu()
                    continue
                mk = k.replace('.', '__')
                if mk not in mods:
                    newpk[k] = v  # frozen q8r tensor
                    continue
                q = mods[mk]
                d = dict(v, scales=(q.s0 * q.theta.exp()).half().cpu())
                if hasattr(q, 'lv'):
                    d['levels'] = q.lv.detach().half().cpu()
                newpk[k] = d
            newpk['norms'] = {n: p.detach().cpu() for n, p in layer.named_parameters() if p.dim() == 1 and 'norm' in n}
            bg.save(f'{outdir}/layer{L:02d}.pt', newpk)
        ex.__dict__.pop('forward', None)
        del h_pre, t_pre, id_pre
        lm.unload_layer(L)
        stream_snap = {k: list(v) for k, v in S.h.items()}
        bg.save(f'{S.ckdir}/streams.pt', stream_fn=lambda L=L, snap=stream_snap: S.save(L + 1, snap))  # bind now: runs on the bg thread after L advances
        log(f'P5 layer {L}: val {val_before:.5f} -> {val_after:.5f} ({"KEEP" if keep else "REVERT"}, {time.time() - t0:.0f}s)')
    bg.flush()
    bg.close()
    if a.skip_eval:
        log(f'P5 {a.tag} {a.qdir or a.alloc}: skipped head + final_eval (kept {kept}/{lm.n_layers})')
        return
    if os.path.exists(f'{qdir}/head.pt'):
        import shutil
        shutil.copy2(f'{qdir}/head.pt', f'{outdir}/head.pt')
    with torch.no_grad():
        Hq, _ = q8_head(lm)
        r = final_eval(lm, S, ids['eval'], ref, head=Hq[0], meta_eval=corp.get('meta', {}).get('eval'))
    r['kept_layers'] = kept
    json.dump(r, open(f'{outdir}/kld.json', 'w'), indent=1)
    nc = f' non_chat_kld {r["kld_non_chat_prompt"]:.4f}' if 'kld_non_chat_prompt' in r else ''
    log(f'P5 {a.tag} {a.qdir or a.alloc}: KLD {r["kld_mean"]:.4f}{nc} p99 {r["kld_p99"]:.3f} top1 {r["top1_agree"]:.3f} (kept {kept}/{lm.n_layers})')


# ======================================================================================

# ======================================================================================
# P5b flip: unfrozen-code Hessian-space pair-flip refinement of a P4 checkpoint (no format change)
# ======================================================================================

def cmd_flip(a):
    """Layer by layer, the student stream runs the P4 model (refined layers so far) and the teacher stream the
    BF16 model. For each pv-coded expert of --proj, collect H_qq = X_q^T X_q and H_tq = X_t^T X_q on the student's
    routing (train rows only), damp both with P4's diagonal prior/damping, and run C.flip_refine. A layer keeps the
    result only if its held-out output rel-MSE vs the teacher (strided val rows, as P5) drops."""
    assert a.proj == 'down', 'gate_up: SiLU makes the linear objective approximate; not wired yet'
    corp = torch.load(f'{a.work}/corpus.pt')
    ref = torch.load(f'{a.work}/ref_top64.pt')
    qdir = f'{a.work}/q_{a.qdir}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    lm = LM(a.src)
    ids = {'calib': corp['calib'], 'eval': corp['eval']}
    S = Streams(f'{a.work}/ck_{a.tag}_{a.qdir}', lm, ids, {'calib': 'calib', 'eval': 'eval', 'teacher': 'calib'})
    n_calib, T_len = ids['calib'].shape
    val_step = max(1, n_calib // max(1, a.val_rows))
    val_rows = list(range(0, n_calib, val_step))[:a.val_rows]
    row_train = torch.ones(n_calib, dtype=torch.bool)
    row_train[val_rows] = False
    E, Hd, I = lm.cfg.num_experts, lm.cfg.hidden_size, lm.cfg.moe_intermediate_size
    kept = 0
    for L in range(S.next, lm.n_layers):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        layer = lm.load_layer(L)
        ex = layer.mlp.experts
        orig_fwd = ex.forward
        cache_t, cache_q = [], []  # per batch: MoE input (bf16, cpu) [+ student top-k]

        def cap_t(h, ti, tw):
            cache_t.append(h.detach().to('cpu', torch.bfloat16))
            return orig_fwd(h, ti, tw)

        def cap_q(h, ti, tw):
            cache_q.append((h.detach().to('cpu', torch.bfloat16), ti.detach().to('cpu', torch.int16)))
            return orig_fwd(h, ti, tw)

        ex.forward = cap_t
        with torch.no_grad():
            tgt = advance(lm, layer, S, 'teacher', ids['calib'], a.bs)
        # teacher expert weights stay on the cpu: X_t needs gate_up, the target needs down
        Wt = {p: getattr(ex, p + '_proj').detach().cpu() for p in ('gate_up', 'down')}
        pk = torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu')
        assert 'norms' not in pk, 'flip refines a P4 checkpoint (P5 output carries trained norms)'
        tens = layer_tensors(layer)

        def deq_experts(proj):
            Qd = torch.empty(Wt[proj].shape, dtype=Wt[proj].dtype)
            for k, p in pk.items():
                if k.startswith(f'experts.{proj}.'):
                    cb = pk.get(f'cb_{proj}_{p["meta"]["codec"]}')
                    q = QT(p, lm.dev, None if cb is None else cb.to(lm.dev).float(), trainable=False)
                    with torch.no_grad():
                        for r, e in enumerate(p['experts']):  # one at a time: a whole entry's temporaries do not fit
                            Qd[e] = q(r)[0].to('cpu', Qd.dtype)
            return Qd

        with torch.no_grad():
            for name, p in pk.items():
                if not name.startswith(('cb_', 'experts.')):
                    m, pname, orig = tens[name]
                    set_param(m, pname, QT(p, lm.dev, trainable=False)()[0].reshape(orig.shape).to(orig.dtype))
            tens = None
            for proj in ('gate_up', 'down'):
                ex._parameters[proj + '_proj'] = None
                torch.cuda.empty_cache()
                set_param(ex, proj + '_proj', deq_experts(proj).to(lm.dev))
        ex.forward = cap_q
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs, keep=False)
        ex.__dict__.pop('forward', None)

        def eval_val():
            num = den = 0.0
            with torch.no_grad():
                for b in range(0, len(val_rows), a.bs):
                    sel = val_rows[b:b + a.bs]
                    x = torch.cat([S.h['calib'][i] for i in sel]).to(lm.dev)
                    y = torch.cat([tgt[i] for i in sel]).to(lm.dev).float()
                    out = lm.run_layer(layer, x, ids['calib'][sel].to(lm.dev)).float()
                    num += (out - y).pow(2).sum().item()
                    den += y.pow(2).sum().item()
            return num / max(den, 1e-30)

        val_before = eval_val()
        # ---- refine every pv entry of the projection, a.echunk experts at a time ----
        newpk = dict(pk)
        f0s = f1s = cst = 0.0
        flips = 0
        for key in [k for k in pk if k.startswith(f'experts.{a.proj}.')]:
            p = pk[key]
            codec = p['meta']['codec']
            if codec not in C.PV_K:
                continue
            cb = pk[f'cb_{a.proj}_{codec}'].to(lm.dev).float()
            grp = C.xcoal_groups(I, codec).to(lm.dev)
            sg = C.signs(I, p['meta']['seed'], lm.dev) if p['meta']['rotate'] else None
            codes_new, sc_new = p['codes'].clone(), p['scales'].clone()
            for c0 in range(0, len(p['experts']), a.echunk):
                sel = p['experts'][c0:c0 + a.echunk]
                n = len(sel)
                Hqq, Htq, Htt = (torch.zeros(n, I, I, device=lm.dev) for _ in range(3))
                cnt = torch.zeros(n, device=lm.dev)
                Wgu_t = Wt['gate_up'][sel].to(lm.dev).float()
                with torch.no_grad():
                    for bi, ((hq, tk), ht) in enumerate(zip(cache_q, cache_t)):
                        rows = torch.arange(bi * a.bs, bi * a.bs + hq.shape[0] // T_len)
                        tr = row_train[rows].repeat_interleave(T_len).to(lm.dev)
                        tk = tk.to(lm.dev).long()
                        hq, ht = hq.to(lm.dev).float(), ht.to(lm.dev).float()
                        for i, e in enumerate(sel):
                            tok = ((tk == e).any(-1) & tr).nonzero()[:, 0]
                            if not len(tok):
                                continue
                            g, u = F.linear(hq[tok], ex.gate_up_proj[e].float()).chunk(2, dim=-1)
                            aq = ex.act_fn(g) * u
                            g, u = F.linear(ht[tok], Wgu_t[i]).chunk(2, dim=-1)
                            at = ex.act_fn(g) * u
                            Hqq[i] += aq.T @ aq
                            Htq[i] += at.T @ aq
                            Htt[i] += at.T @ at
                            cnt[i] += len(tok)
                    del Wgu_t
                    # P4's damping, added identically to all three: no tokens -> plain ||Wh - W||^2
                    w_prior = (a.prior - cnt).clamp_min(0)
                    mean_diag = torch.diagonal(Hqq, dim1=-2, dim2=-1).sum() / (I * cnt.sum().clamp_min(1))
                    damp = (0.08 + 2.0 * I / (cnt + I)).clamp(0.08, 1.0)
                    lam = w_prior * mean_diag + damp * (torch.diagonal(Hqq, dim1=-2, dim2=-1).mean(-1) + w_prior * mean_diag)
                    lamI = lam[:, None, None] * torch.eye(I, device=lm.dev)
                    Hqq, Htq, Htt = Hqq + lamI, Htq + lamI, Htt + lamI
                    W = Wt[a.proj][sel].to(lm.dev).float()
                    if sg is not None:
                        Hqq, Htq, Htt, W = C.rot_hessian(Hqq, sg), C.rot_hessian(Htq, sg), C.rot_hessian(Htt, sg), C.rot(W, sg)
                    cn, sn, f0, f1, nf = C.flip_refine(W, Hqq, Htq, p['codes'][c0:c0 + n].to(lm.dev),
                                                       p['scales'][c0:c0 + n].to(lm.dev), cb, grp, passes=a.passes, nn=a.nn)
                    codes_new[c0:c0 + n], sc_new[c0:c0 + n] = cn.cpu(), sn.cpu()
                    const = ((W @ Htt) * W).sum()   # ||W X_t||^2 + lam ||W||^2: makes f a relative error
                    f0s += (f0.sum() + const).item()
                    f1s += (f1.sum() + const).item()
                    cst += const.item()
                    flips += nf
                del Hqq, Htq, Htt, W
                torch.cuda.empty_cache()
            newpk[key] = dict(p, codes=codes_new, scales=sc_new)
        # ---- gate: keep the layer only if held-out output error vs the teacher drops ----
        P4_dn = ex.down_proj
        pk_p4, pk = pk, newpk
        with torch.no_grad():
            ex._parameters['down_proj'] = None
            set_param(ex, 'down_proj', deq_experts('down').to(lm.dev))
        val_after = eval_val()
        keep = val_after < val_before
        if keep:
            kept += 1
        else:
            pk = pk_p4
            with torch.no_grad():
                set_param(ex, 'down_proj', P4_dn)
        del P4_dn, cache_q, cache_t, Wt
        with torch.no_grad():
            advance(lm, layer, S, 'calib', ids['calib'], a.bs)
            advance(lm, layer, S, 'eval', ids['eval'], a.bs * 2)
        torch.save(pk, f'{outdir}/layer{L:02d}.pt')
        lm.unload_layer(L)
        del pk, pk_p4, newpk, tgt
        torch.cuda.empty_cache()
        S.save(L + 1)
        log(f'P5b {a.tag} layer {L}: {a.proj} obj rel {f0s / max(cst, 1e-30):.5f} -> {f1s / max(cst, 1e-30):.5f}, '
            f'{flips} flips; val {val_before:.5f} -> {val_after:.5f} ({"KEEP" if keep else "REVERT"}, {time.time() - t0:.0f}s, '
            f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)')
    import shutil
    shutil.copy2(f'{qdir}/head.pt', f'{outdir}/head.pt')
    with torch.no_grad():
        Hq, _ = q8_head(lm)
        r = final_eval(lm, S, ids['eval'], ref, head=Hq[0], meta_eval=corp.get('meta', {}).get('eval'))
    r['kept_layers'] = kept
    json.dump(r, open(f'{outdir}/kld.json', 'w'), indent=1)
    log(f'P5b {a.tag} {a.qdir}: KLD {r["kld_mean"]:.4f} p99 {r["kld_p99"]:.3f} top1 {r["top1_agree"]:.3f} (kept {kept}/{lm.n_layers})')


# ======================================================================================
# 1E route: refit each layer's router on the quantized model's own MoE inputs to reproduce the teacher's routing
# ======================================================================================

def teacher_pack(logits, k):
    """Router logits [N,E] f32 -> (top-k logits f16, ids i16, logsumexp f32, log tail mass f32)."""
    v, i = logits.topk(k, -1)
    lse = torch.logsumexp(logits, -1)
    lt = torch.logsumexp(logits.scatter(1, i, -torch.inf), -1) - lse
    return v.half(), i.short(), lse, lt


def route_kl(logits, t):
    """KL(teacher || student) over the teacher's top-k experts plus one tail bucket, per position. t = teacher_pack."""
    tv, ti, lse, lt = t
    ti = ti.long()
    ls = torch.log_softmax(logits, -1)
    lps = ls.gather(1, ti)
    lpt = tv.float() - lse[:, None]
    lts = torch.logsumexp(logits.scatter(1, ti, -torch.inf), -1) - torch.logsumexp(logits, -1)
    return (lpt.exp() * (lpt - lps)).sum(1) + lt.exp() * (lt - lts)


def route_metrics(W, X, t, dev, chunk=32768):
    """Mean top-k KL, top-8 Jaccard and normalized top-8 weight overlap of router W [E,H] on X [N,H], vs the teacher.
    Runs the router as the runtime does (bf16 linear, f32 softmax); X streams in chunks."""
    Wb = W.to(dev, torch.bfloat16)
    kl = jac = ov = 0.0
    for c in range(0, len(X), chunk):
        sl = slice(c, c + chunk)
        lg = F.linear(X[sl].to(dev, torch.bfloat16), Wb).float()
        tt = tuple(x[sl].to(dev) for x in t)
        kl += route_kl(lg, tt).sum().item()
        ps, js = torch.softmax(lg, -1).topk(8, -1)
        pt = (tt[1][:, :8].long(), (tt[0][:, :8].float() - tt[2][:, None]).exp())
        eq = pt[0][:, :, None] == js[:, None, :]                     # [n,8t,8s]
        jac += (eq.sum((1, 2)).float() / (16 - eq.sum((1, 2)).float())).sum().item()
        wt, ws = pt[1] / pt[1].sum(1, keepdim=True), ps / ps.sum(1, keepdim=True)
        ov += torch.minimum(wt, (eq * ws[:, None, :]).sum(2)).sum().item()
    n = len(X)
    return dict(kl=kl / n, jac=jac / n, ov=ov / n)


def fit_router(W0, Xtr, ttr, Xva, tva, dev, lam=1e-2, lr=1e-3, steps=400, batch=65536, every=25, seed=0,
               rank=16, dw_max=0.06, metric='ov'):
    """Fit dW = A B (rank `rank`, 0 = full rank) so the router reproduces the teacher's top-k routing on the P4
    model's own inputs: minimize KLtop(teacher || softmax(X (W0 + A B)^T)) + lam ||A B||^2 / ||W0||^2 by Adam in
    fp32, then keep the (A, B) with the best held-out `metric` ('ov' = weighted top-8 routing overlap, higher is
    better; 'kl' = KLtop, lower is better), checked at step 0 and every `every` steps.

    87 train rows cannot identify 524K weights per layer (cal4c's trap), so dW is low-rank: A [E,r] = 0 and
    B [r,H] ~ N(0, 1/H), which is 36,864 parameters at r=16 and starts exactly at dW = 0. Every step A is rescaled
    so ||dW||/||W0|| <= dw_max: the drift correction is bounded by construction, not by hoping lam is small enough.
    """
    g = torch.Generator().manual_seed(seed)
    W0 = W0.to(dev).float()
    Xtr, ttr = Xtr.to(dev), tuple(x.to(dev) for x in ttr)
    if rank:
        A = torch.zeros(W0.shape[0], rank, device=dev, requires_grad=True)
        B = (torch.randn(rank, W0.shape[1], generator=g) / W0.shape[1] ** 0.5).to(dev).requires_grad_(True)
        par = [A, B]
    else:
        A, B = torch.zeros_like(W0, requires_grad=True), None
        par = [A]

    def dW():
        return A if B is None else A @ B

    opt = torch.optim.Adam(par, lr=lr)
    den = W0.pow(2).sum()
    n0 = W0.norm()

    def better(new, old):  # 'ov' is maximized, 'kl' minimized
        return new > old if metric == 'ov' else new < old

    m = route_metrics((W0 + dW()).detach(), Xva, tva, dev)
    best = (m[metric], 0, dW().detach().clone(), m)
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(Xtr), (min(batch, len(Xtr)),), generator=g).to(dev)
        d = dW()
        loss = route_kl(F.linear(Xtr[idx].float(), W0 + d), tuple(x[idx] for x in ttr)).mean() \
            + lam * d.pow(2).sum() / den
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():                      # hard cap: scaling A scales dW exactly
            rel = dW().norm() / n0
            if rel > dw_max:
                A.mul_(dw_max / rel)
        if step % every == 0 or step == steps:
            m = route_metrics((W0 + dW()).detach(), Xva, tva, dev)
            if better(m[metric], best[0]):
                best = (m[metric], step, dW().detach().clone(), m)
    return best[2].cpu(), best[1], best[3]


def _test_gptaq():
    """gptaq_shift is the least-squares minimizer of ||M X_q - W X_t||: with a drift that is a linear map of X_q it
    cancels the error completely (that is what a quantized layer's upstream drift looks like, since X_t and X_q
    are the same stream with a small coherent perturbation), with an incoherent drift it still beats plain W but
    cannot be zero (the orthogonal part is irreducible). alpha=0 is a no-op, dH=0 experts do not move, and damping
    shrinks the shift monotonically."""
    torch.manual_seed(0)
    E, R, K, N = 3, 4, 16, 96
    W = torch.randn(E, R, K)
    Xq = torch.randn(N, K)
    Hqq = (Xq.T @ Xq)[None].repeat(E, 1, 1)
    err = lambda M, e, Xt: ((M[e] @ Xq.T - W[e] @ Xt.T).norm() / (W[e] @ Xt.T).norm()).item()

    Xt = Xq @ (torch.eye(K) + 0.2 * torch.randn(K, K) / K ** 0.5)      # coherent drift: lives in span(X_q)
    dH = (Xt - Xq).T @ Xq
    Wadj = gptaq_shift(W, Hqq, torch.stack([dH] * E), 0.0, 1.0, damp_floor=0.0)
    print(f'coherent drift: plain {err(W, 0, Xt):.2e} -> gptaq(alpha=1) {err(Wadj, 0, Xt):.2e}')
    assert err(W, 0, Xt) > 1e-2 and err(Wadj, 0, Xt) < 1e-4

    Xt = Xq + 0.3 * torch.randn(N, K)                                  # incoherent drift: partially irreducible
    dH = (Xt - Xq).T @ Xq
    Wadj = gptaq_shift(W, Hqq, torch.stack([dH, dH, torch.zeros_like(dH)]), 0.0, 1.0)
    print(f'noisy drift:    plain {err(W, 0, Xt):.4f} -> gptaq(alpha=1) {err(Wadj, 0, Xt):.4f}')
    assert err(Wadj, 0, Xt) < err(W, 0, Xt)
    assert torch.allclose(gptaq_shift(W, Hqq, torch.stack([dH] * E), 0.0, 0.0), W), 'alpha=0 must be a no-op'
    assert torch.allclose(Wadj[2], W[2], atol=1e-6), 'an expert with no drift must not move'
    norms = [(gptaq_shift(W, Hqq, torch.stack([dH] * E), d, 1.0) - W).norm().item() for d in (0.1, 0.5, 1.0)]
    print('shift norm vs damping:', [f'{n:.4g}' for n in norms])
    assert norms[0] > norms[1] > norms[2]
    Hbad = torch.outer(Xq[0], Xq[0])[None]                            # rank-1 H: a cold expert
    Sbad = gptaq_shift(W[:1], Hbad, torch.randn(K, K)[None], 0.08, 1.0) - W[:1]
    print(f'rank-1 H: shift {Sbad.norm().item():.4g} vs bound {0.25 * W[:1].norm().item():.4g}')
    assert torch.isfinite(Sbad).all() and Sbad.norm() <= 0.25 * W[:1].norm() + 1e-5
    print('gptaq selftest ok')


def _test_route_fit():
    """fit_router: under a linear input drift a rank-16 dW raises held-out weighted overlap and lowers top-8 KL
    (the metric the gate uses), the hard cap holds ||dW||/||W0|| at dw_max, and with a huge lam dW stays ~0."""
    torch.manual_seed(0)
    E, H, N = 256, 64, 6000
    W0 = torch.randn(E, H)
    X = torch.randn(N, H)
    Xs = X + X @ (0.4 * torch.randn(H, H) / H ** 0.5)           # student inputs: teacher's plus a fixed linear drift
    t = teacher_pack(F.linear(X.bfloat16(), W0.bfloat16()).float(), 8)
    sp = lambda x, a, b: tuple(y[a:b] for y in x) if isinstance(x, tuple) else x[a:b]
    tr, va = (0, 5000), (5000, N)
    args = (W0, Xs[:5000].bfloat16(), sp(t, *tr), Xs[5000:].bfloat16(), sp(t, *va), 'cpu')
    m0 = route_metrics(W0, Xs[5000:], sp(t, *va), 'cpu')
    for lam, rank, cap in ((1e-3, 16, 0.06), (1e-3, 0, 0.06), (1e9, 16, 0.06)):
        dW, st, mv = fit_router(*args, lam=lam, lr=1e-2, steps=300, batch=2048, rank=rank, dw_max=cap)
        m1 = route_metrics(W0 + dW, Xs[5000:], sp(t, *va), 'cpu')
        rel = (dW.norm() / W0.norm()).item()
        print(f'lam {lam:g} rank {rank}: val kl {m0["kl"]:.4f} -> {m1["kl"]:.4f}, jac {m0["jac"]:.3f} -> '
              f'{m1["jac"]:.3f}, ov {m0["ov"]:.3f} -> {m1["ov"]:.3f}, |dW|/|W0| {rel:.4f} (cap {cap}), best step {st}')
        assert rel <= cap + 1e-6, f'norm cap not enforced: {rel:.4f} > {cap}'
        if lam < 1:
            assert m1['ov'] > m0['ov'] and m1['kl'] < m0['kl']
        else:
            assert rel < 0.01
    print('route selftest ok')


class _Stop(Exception):
    pass


def cmd_route(a):
    """1E: layer by layer (strictly sequential), refit the router on the P4 student's own MoE inputs so it reproduces
    the BF16 teacher's routing (top-k KL + L2 anchor to the BF16 router), re-quantize to q8r, and keep it only if the
    held-out KLtop of the re-quantized router beats the P4 one. Overlay: <qdir>_<tag>/routers.pt {layer: packed gate}."""
    corp = torch.load(a.corpus)['rows']
    qdir = f'{a.work}/q_{a.qdir}'
    outdir = f'{qdir}_{a.tag}'
    os.makedirs(outdir, exist_ok=True)
    lm = LM(a.src)
    ids = corp
    N, T = ids.shape
    S = Streams(f'{a.work}/ck_{a.tag}_{a.qdir}', lm, {'c': ids}, {'teacher': 'c', 'student': 'c'})
    nv = max(1, round(N * a.val_frac))
    g = torch.Generator().manual_seed(0)
    tpos = torch.arange((N - nv) * T)                      # train rows come first, the val block is the tail
    tpos = tpos[torch.randperm(len(tpos), generator=g)[:a.fit_tokens]].sort().values
    jpath, opath = f'{outdir}/route.json', f'{outdir}/routers.pt'
    resume = S.next > 0 and os.path.exists(jpath) and os.path.exists(opath)
    logs = json.load(open(jpath))['layers'] if resume else []
    overlay = torch.load(opath) if resume else {}
    lo, hi = (int(x) for x in a.layers.split(':')) if a.layers else (0, lm.n_layers)
    for L in range(max(S.next, lo), min(hi, lm.n_layers)):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        layer = lm.load_layer(L)
        gate = layer.mlp.gate

        def cap_t(mod, inp, out):
            cap.append(tuple(x.cpu() for x in teacher_pack(out[0].float().reshape(-1, out[0].shape[-1]), a.topk)))
        cap = []
        hk = gate.register_forward_hook(cap_t)
        with torch.no_grad():
            advance(lm, layer, S, 'teacher', ids, a.bs)
        hk.remove()
        tp = tuple(torch.cat(x) for x in zip(*cap))        # per position: top-k logits, ids, lse, log tail
        del cap
        pk = torch.load(f'{qdir}/layer{L:02d}.pt', map_location='cpu')
        tens = layer_tensors(layer)
        m, pname, orig = tens['mlp.gate.weight']
        W0 = orig.detach().float().cpu()                   # the anchor is the BF16 router, not the q8r one
        with torch.no_grad():
            for name, p in pk.items():
                if name.startswith('experts.'):
                    cb = pk.get(f'cb_{name.split(".")[1]}_{p["meta"]["codec"]}')
                    q = QT(p, lm.dev, None if cb is None else cb.to(lm.dev).float(), trainable=False)
                    P = getattr(layer.mlp.experts, name.split('.')[1] + '_proj')
                    for r, e in enumerate(p['experts']):   # one at a time: a whole entry's temporaries do not fit
                        P.data[e] = q(r)[0].to(P.dtype)
                elif not name.startswith('cb_'):
                    mm, pn, o = tens[name]
                    set_param(mm, pn, QT(p, lm.dev, trainable=False)()[0].reshape(o.shape).to(o.dtype))
        tens = None

        def cap_s(mod, inp):                               # the MoE input; the outputs are not needed
            cap.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to('cpu', torch.bfloat16))
            raise _Stop
        cap = []
        hk = gate.register_forward_pre_hook(cap_s)
        with torch.no_grad():
            for b, h in batches(S.h['student'], a.bs):
                try:
                    lm.run_layer(layer, h.to(lm.dev), ids[b:b + h.shape[0]].to(lm.dev))
                except _Stop:
                    pass
        hk.remove()
        Xs = torch.cat(cap)
        del cap
        Xtr, Xva = Xs[tpos], Xs[(N - nv) * T:]
        del Xs
        ttr, tva = tuple(x[tpos] for x in tp), tuple(x[(N - nv) * T:] for x in tp)
        del tp
        dW, best, mv = fit_router(W0, Xtr, ttr, Xva, tva, lm.dev, lam=a.lam, lr=a.lr, steps=a.steps,
                                  rank=a.rank, dw_max=a.dw_max, metric='ov')
        Wn, pkn = quant_tensor((W0 + dW).to(lm.dev)[None], 'q8r', False, L)   # as P4's trunk: RTN q8r, unrotated
        Wn = Wn[0].to(orig.dtype)
        Wp = QT(pk['mlp.gate.weight'], lm.dev, trainable=False)()[0].reshape(orig.shape).to(orig.dtype)
        m_bf, m0, m1 = (route_metrics(w, Xva, tva, lm.dev) for w in (W0, Wp, Wn))
        # gate on the routing the runtime actually uses: the q8r router must beat P4's by ov_margin on
        # held-out weighted top-8 overlap (the top-32 KL this used to score moves mass to experts the
        # model never selects, which is how the first 1E pass got -23% KLtop and +0.0055 eval6)
        keep = m1['ov'] > m0['ov'] + a.ov_margin
        if keep:
            overlay[L] = pkn
        with torch.no_grad():
            set_param(m, pname, Wn if keep else Wp)
            advance(lm, layer, S, 'student', ids, a.bs)
        logs.append(dict(layer=L, kl_bf=m_bf['kl'], ov_bf=m_bf['ov'], kl_before=m0['kl'], kl_after=m1['kl'],
                         jac_before=m0['jac'], jac_after=m1['jac'], ov_before=m0['ov'], ov_after=m1['ov'],
                         ov_val_fit=mv['ov'], dw_rel=(dW.norm() / W0.norm()).item(), best_step=best, kept=keep,
                         rank=a.rank, dw_max=a.dw_max, ov_margin=a.ov_margin, sec=time.time() - t0,
                         peak_gib=torch.cuda.max_memory_allocated() / 2**30))
        torch.save(overlay, opath + '.tmp')
        os.replace(opath + '.tmp', opath)
        json.dump(dict(args=vars(a), layers=logs), open(jpath + '.tmp', 'w'), indent=1)
        os.replace(jpath + '.tmp', jpath)
        lm.unload_layer(L)
        del Xtr, Xva, ttr, tva, pk, pkn
        torch.cuda.empty_cache()
        S.save(L + 1)
        d = logs[-1]
        log(f'1E {a.tag} layer {L}: w-overlap {d["ov_before"]:.4f} -> {d["ov_after"]:.4f} '
            f'({d["ov_after"] - d["ov_before"]:+.4f}, bf16 {d["ov_bf"]:.4f}), top8 jac {d["jac_before"]:.4f} -> '
            f'{d["jac_after"]:.4f}, KLtop8 {d["kl_before"]:.5f} -> {d["kl_after"]:.5f}, |dW|/|W0| {d["dw_rel"]:.4f} '
            f'(rank {a.rank}, step {best}), {"KEEP" if keep else "ROLLBACK"}, {d["sec"]:.0f}s, '
            f'peak {d["peak_gib"]:.1f} GiB')
    log(f'1E {a.tag} {a.qdir}: kept {sum(d["kept"] for d in logs)}/{len(logs)} routers')



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default=os.path.expanduser('~/bcq/src'))
    p.add_argument('--work', default=os.path.expanduser('~/bcq/work'))
    sp = p.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('corpus')
    c.add_argument('--chat', required=True)
    c.add_argument('--code', nargs='+', required=True)
    c.add_argument('--docs', required=True)
    c.add_argument('--cache', default=os.path.expanduser('~/bcq/hfdata'))
    c.add_argument('--calib-rows', type=int, default=64)
    c.add_argument('--calib-len', type=int, default=2048)
    c.add_argument('--eval-len', type=int, default=1024)
    c.add_argument('--out', default=None)
    s = sp.add_parser('stats')
    s.add_argument('--bs', type=int, default=4)
    s = sp.add_parser('sense')
    s.add_argument('--rows', type=int, default=8)
    s.add_argument('--bs', type=int, default=8)
    s = sp.add_parser('alloc')
    s.add_argument('--bpw', type=float, default=2.37)
    s.add_argument('--name', default='alloc500k')
    s.add_argument('--ladder', default='pv2,pv25,nf4b', help='codec ladder, cheapest first (v4: pv2,pv25,pv3,nf4b)')
    s.add_argument('--scales', choices=('fp16', 'u8'), default='fp16',
                   help='group-scale format: fp16 (2B/group) or u8 (1B/group + fp16 row super-scale, V5-2A)')
    s.add_argument('--lam', type=float, default=None,
                   help='domain-max routing: p_eff = (lam*mean_d p + (1-lam)*max_d p)^alpha (needs per-domain P1 stats)')
    s.add_argument('--alpha', type=float, default=1.0)
    s.add_argument('--casa', action='store_true',
                   help='Step 1.3: CASA-inspired diagonal Kronecker-factored activation sensitivity (input/output factors)')
    s.add_argument('--casa-max-kappa', type=float, default=100.0,
                   help='Step 1.3: cap on sqrt(kappa_in*kappa_out) CASA multiplier')
    s.add_argument('--mixquant-tail', action='store_true',
                   help='Step 1.3: MIXQUANT-style tail regularization (per-layer floor, lowest-tier cap, high-bit safeguard)')
    s.add_argument('--min-layer-bpw', type=float, default=2.50,
                   help='Step 1.3 --mixquant-tail: minimum per-layer expert bpw floor')
    s.add_argument('--max-low-frac', type=float, default=0.60,
                   help='Step 1.3 --mixquant-tail: maximum fraction of a layer experts at lowest codec')
    s.add_argument('--min-high-frac', type=float, default=0.01,
                   help='Step 1.3 --mixquant-tail: minimum fraction of a layer experts at highest codec')
    s.add_argument('--resident-base-json', default=None,
                   help='Step 1.3: optional existing bcq.json to read fixed trunk+lm_head bytes for resident_total guard')
    s.add_argument('--expert-profile', action='append', default=None,
                   help='Upgrade #2: PreonStar --expert-profile JSON v1 (or fallback dict) path(s); repeatable or comma-separated')
    s.add_argument('--profile-bcq-json', default=None,
                   help='Upgrade #2: optional packed bcq.json used to invert per-layer hot->cold expert_perm back to HF expert IDs')
    s.add_argument('--profile-alpha', type=float, default=0.5,
                   help='Upgrade #2: session routing mass blend weight in [0, 1] (capped at 1 - --reserve-floor)')
    s.add_argument('--reserve-floor', type=float, default=0.25,
                   help='Upgrade #2: minimum general-domain routing mass weight in [0, 1] (guarantees general floor)')
    s.add_argument('--fisher-hout', default=None,
                   help='Upgrade #4: path to fisher_hout.pt from code/bcq_fisher.py (1-bwd diagonal H_out Fisher)')
    s.add_argument('--fisher-power', type=float, default=1.0,
                   help='Upgrade #4: tempering exponent for Fisher scores (1.0=exact, 0.5=sqrt-damped, 0.0=uniform)')
    s.add_argument('--fisher-norm', choices=('p2', 'fisher'), default='p2',
                   help='Upgrade #4: p2 keeps P2 proj_kld/n_layers budgets; fisher allocates globally across layers/projs')
    s.add_argument('--fisher-eb-k0', type=float, default=0.0,
                   help='Upgrade #4: optional Empirical-Bayes shrinkage pseudo-count toward layer active mean (0=off)')
    s = sp.add_parser('gptq')
    s.add_argument('--alloc', default='alloc500k')
    s.add_argument('--recipe', default=None)
    s.add_argument('--tag', default='')
    s.add_argument('--bs', type=int, default=4)
    s.add_argument('--hchunk', type=int, default=32)
    s.add_argument('--prior', type=float, default=256)
    s.add_argument('--teacher-inputs', action='store_true')
    s.add_argument('--qronos-retract', action='store_true',
                   help='Step 1.1: spherical norm retraction Pi_||w||(q) after dequantization (no format change)')
    s.add_argument('--qronos-alpha', type=float, default=1.0,
                   help='Step 1.1 spherical retraction alpha (0=off, 1=full Pi_||w||)')
    s.add_argument('--gptaq-alpha', type=float, default=0.0,
                   help='GPTAQ asymmetric shift W_adj = W + alpha (W dH) H^-1 (0 = plain GPTQ)')
    s.add_argument('--layer-mse', action='store_true',
                   help='log each layer output rel-MSE vs the BF16 teacher (works at alpha 0 too)')
    s.add_argument('--scales', choices=('fp16', 'u8'), default='fp16',
                   help='group-scale format to pack: fp16 (2B/group) or u8 (1B/group + fp16 row super-scale, V5-2A)')
    s.add_argument('--cb', choices=('gauss', 'fit'), default='gauss',
                   help='pair-VQ codebook: gauss = shared analytic N(0,1) (baseline), fit = one Lloyd-Max codebook '
                        'per (layer, projection) fitted on its rotated weights (V5-2B)')
    s.add_argument('--cholesky-fp64', action='store_true',
                   help='Upgrade #1: run GPTQ Cholesky inversion in exact FP64 (single-pass reverse Cholesky + triangular solve)')
    s.add_argument('--cholesky-fp64-device', choices=('cpu', 'gpu'), default='cpu',
                   help='Upgrade #1: device for exact FP64 Cholesky when --cholesky-fp64 is set (default cpu: RTX 3080 has 1/64 FP64)')
    s.add_argument('--exclude-sinks', action='store_true',
                   help='SinkTokenPolicy: exclude/down-weight pos<--sink-pos and BOS/EOS sink rows from GPTQ Hessians')
    s.add_argument('--sink-pos', type=int, default=1,
                   help='SinkTokenPolicy: number of leading sequence positions treated as attention sinks (default 1)')
    s.add_argument('--sink-weight', type=float, default=0.0,
                   help='SinkTokenPolicy: Hessian weight for sink rows in [0, 1) (default 0.0 = exclude completely)')
    s.add_argument('--layers', default=None, help='A:B layer range (smoke test); default all layers')
    s.add_argument('--skip-eval', action='store_true', help='skip q8_head + final_eval at the end (tuning runs)')
    s.add_argument('--format', choices=('v3', 'v4'), default='v3', help='v4 = Spinor pair-VQ (bcq_spinor.py), same size; bcq_pack.py cannot pack it yet')
    s.add_argument('--flip-passes', type=int, default=2, help='v4: flip_refine passes')
    s = sp.add_parser('polish')
    s.add_argument('--alloc', default='alloc500k')
    s.add_argument('--qdir', default=None, help='input q_<qdir> suffix if different from --alloc')
    s.add_argument('--bs', type=int, default=4)
    s.add_argument('--bs-train', type=int, default=2)
    s.add_argument('--rows', type=int, default=56)
    s.add_argument('--val-rows', type=int, default=8)
    s.add_argument('--seq', type=int, default=512)
    s.add_argument('--tag', default='polish', help='output q_<qdir>_<tag>; distill = polish with more steps')
    s.add_argument('--epochs', type=int, default=2)
    s.add_argument('--lr', type=float, default=1e-3)
    s.add_argument('--layers', default=None, help='A:B layer range (smoke test); default all layers')
    s.add_argument('--skip-eval', action='store_true', help='skip q8_head + final_eval at the end (tuning runs)')
    s = sp.add_parser('flip')
    s.add_argument('--qdir', required=True, help='P4 output q_<qdir> to refine')
    s.add_argument('--proj', default='down')
    s.add_argument('--tag', default='flip')
    s.add_argument('--bs', type=int, default=2)
    s.add_argument('--val-rows', type=int, default=8)
    s.add_argument('--echunk', type=int, default=32)
    s.add_argument('--passes', type=int, default=3)
    s.add_argument('--nn', type=int, default=4)
    s.add_argument('--prior', type=float, default=256)
    s = sp.add_parser('route')
    s.add_argument('--qdir', required=True, help='P4 output q_<qdir> whose routers are refit')
    s.add_argument('--corpus', required=True, help='.pt with rows = int token ids [N, T] (bench/make_routerset.py)')
    s.add_argument('--val-frac', type=float, default=0.125)
    s.add_argument('--tag', default='route')
    s.add_argument('--bs', type=int, default=2)
    s.add_argument('--lam', type=float, default=1e-2)
    s.add_argument('--lr', type=float, default=1e-3)
    s.add_argument('--steps', type=int, default=400)
    s.add_argument('--fit-tokens', type=int, default=262144)
    s.add_argument('--topk', type=int, default=8, help='teacher top-k for the KL; keep it at the runtime top-k')
    s.add_argument('--rank', type=int, default=16, help='rank of dW = A B; 0 = full rank (524K params)')
    s.add_argument('--dw-max', type=float, default=0.06, help='hard cap on ||dW||/||W0|| while fitting')
    s.add_argument('--ov-margin', type=float, default=0.0005,
                   help='keep a layer only if held-out q8r weighted overlap beats P4 by this much')
    s.add_argument('--layers', default=None, help='A:B layer range (smoke test); default all layers')
    h = sp.add_parser('heal', help='Upgrade #3: +0 B end-to-end forward-KL row-scale healing (delegates to bcq_heal.py)')
    import bcq_heal as _bcq_heal  # noqa: E402
    _bcq_heal.add_heal_args(h)
    presets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recipes', 'presets.json')))
    p.add_argument('--preset', default='bcq-v4', choices=sorted(k for k in presets if not k.startswith('_')),
                   help='alloc/gptq defaults from recipes/presets.json (explicit flags override)')
    pre, _ = p.parse_known_args()
    for cmd, defaults in presets[pre.preset].items():
        if cmd in sp.choices:
            sp.choices[cmd].set_defaults(**defaults)
    a = p.parse_args()
    if a.cmd == 'corpus' and a.out is None:
        a.out = a.work
    torch.manual_seed(0)
    if a.cmd == 'heal':
        _bcq_heal.cmd_heal(a)
        return
    if a.cmd == 'gptq' and a.format == 'v4':
        import bcq_spinor
        log('BCQ v4 format: no packer or runtime loader yet; use --preset bcq-m for a pack that runs on the BC-250')
        globals()['quant_tensor'] = bcq_spinor.make_quant_tensor(quant_tensor, layer_seed, a.flip_passes)
    globals()['cmd_' + a.cmd](a)


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        _test_route_fit()
    elif sys.argv[1:] == ['--selftest-gptaq']:
        _test_gptaq()
    else:
        main()
