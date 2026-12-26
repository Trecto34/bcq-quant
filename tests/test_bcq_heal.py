#!/usr/bin/env python3
"""CPU-only unit tests for code/bcq_heal.py (+0 B end-to-end forward-KL row-scale healing).

Run with:
  ~/bcq/.venv/bin/python tests/test_bcq_heal.py
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))

import bcq_codecs as C  # noqa: E402
import bcq_heal as H  # noqa: E402
import bcq_pack as P  # noqa: E402
import bcq_quant as Q  # noqa: E402


# ======================================================================================
# Tiny synthetic 3-layer MoE model matching Qwen4 qdir packed schema
# ======================================================================================

class TinyExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int):
        super().__init__()
        self.num_experts = num_experts
        self.act_fn = F.silu
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * (hidden ** -0.5))
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * (inter ** -0.5))

    def forward(self, hidden: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok_all = order // top_k_index.shape[1]
        kp_all = order % top_k_index.shape[1]
        st = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            tok, kp = tok_all[st:st + n], kp_all[st:st + n]
            st += n
            g, u = F.linear(hidden[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            a = self.act_fn(g) * u
            y = F.linear(a, self.down_proj[e]) * top_k_weights[tok, kp][:, None]
            out = out.index_add(0, tok, y)
        return out


class TinySelfAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)


class TinyLinearAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.out_proj = nn.Linear(hidden, hidden, bias=False)


class TinySharedExpert(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class TinyMLP(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, topk: int = 2):
        super().__init__()
        self.topk = topk
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.experts = TinyExperts(num_experts, hidden, inter)
        self.shared_expert = TinySharedExpert(hidden, inter)
        self.shared_gate = nn.Linear(hidden, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, Hd = x.shape
        xf = x.reshape(-1, Hd)
        logits = self.gate(xf)
        tw, ti = torch.softmax(logits, dim=-1).topk(self.topk, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        ye = self.experts(xf, ti, tw)
        ys = self.shared_expert.down_proj(F.silu(self.shared_gate(xf)))
        return (ye + ys).reshape(B, T, Hd)


class TinyLayer(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, hc_count: int = 2):
        super().__init__()
        self.hc_count = hc_count
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.self_attn = TinySelfAttn(hidden)
        self.linear_attn = TinyLinearAttn(hidden)
        self.mlp = TinyMLP(num_experts, hidden, inter)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        Hd = D // self.hc_count
        x = h.view(B, T, self.hc_count, Hd).mean(dim=2)
        u = self.norm1(x)
        a_out = self.self_attn.o_proj(F.gelu(self.self_attn.q_proj(u))) + self.linear_attn.out_proj(u)
        x = x + 0.5 * a_out
        m_out = self.mlp(self.norm2(x))
        x = x + 0.5 * m_out
        return h + x.unsqueeze(2).expand(B, T, self.hc_count, Hd).reshape(B, T, D)


def _pack_layer_qdir(
    layer: TinyLayer,
    L: int,
    *,
    expert_scales: str = 'u8',
    trunk_scales: str = 'fp16',
    scale_jitter: torch.Tensor | float = 1.0,
    seed: int = 0,
) -> dict:
    """Quantize a TinyLayer into the real bcq_quant layerXX.pt dict format."""
    pk: dict = {}
    E = layer.mlp.experts.num_experts
    # Split experts across two codecs (pv2 + nf4b) to exercise multi-chunk/multi-codec paths.
    cb_gu = C.gauss_codebook(C.PV_K['pv2'], 'cpu')
    cb_dn = C.gauss_codebook(C.PV_K['pv2'], 'cpu')
    pk['cb_gate_up_pv2'] = cb_gu
    pk['cb_gate_up_nf4b'] = None
    pk['cb_down_pv2'] = cb_dn
    pk['cb_down_nf4b'] = None

    g = torch.Generator().manual_seed(seed + 100 * L)
    for proj, Wall in (('gate_up', layer.mlp.experts.gate_up_proj.detach()),
                       ('down', layer.mlp.experts.down_proj.detach())):
        for codec, ex_list in (('pv2', list(range(E // 2))), ('nf4b', list(range(E // 2, E)))):
            cb = cb_gu if (codec == 'pv2' and proj == 'gate_up') else (cb_dn if codec == 'pv2' else None)
            _Wq, entry = Q.quant_tensor(Wall[ex_list], codec, True, L, cb=cb)
            if isinstance(scale_jitter, (int, float)) and scale_jitter != 1.0:
                jit = torch.exp((torch.rand(entry['scales'].shape[:-1], generator=g) * 2 - 1) * float(scale_jitter))
                entry['scales'] = entry['scales'].float() * jit.unsqueeze(-1)
            if expert_scales == 'u8':
                entry['scales'] = C.u8_scales(entry['scales'])
            else:
                entry['scales'] = entry['scales'].half().float()
            entry['experts'] = ex_list
            pk[f'experts.{proj}.{codec}.0'] = entry

    # Quantize dense trunk tensors (including trunk_out + q_proj + router).
    trunk_specs = [
        ('self_attn.q_proj.weight', layer.self_attn.q_proj.weight.detach(), 'q8r', False),
        ('self_attn.o_proj.weight', layer.self_attn.o_proj.weight.detach(), 'q8r', False),
        ('linear_attn.out_proj.weight', layer.linear_attn.out_proj.weight.detach(), 'q6r', True),
        ('mlp.shared_expert.down_proj.weight', layer.mlp.shared_expert.down_proj.weight.detach(), 'q8r', False),
        ('mlp.gate.weight', layer.mlp.gate.weight.detach(), 'q8r', False),
    ]
    for name, W, codec, rot in trunk_specs:
        _Wq, entry = Q.quant_tensor(W[None], codec, rot, L)
        if trunk_scales == 'u8':
            entry['scales'] = C.u8_scales(entry['scales'])
        else:
            entry['scales'] = entry['scales'].half().float()
        pk[name] = entry
    return pk


class SyntheticMoEAdapter:
    """Minimal layer-streamed adapter matching Qwen4QdirAdapter's interface (CPU)."""

    def __init__(
        self,
        embed_weight: torch.Tensor,
        mixer: nn.Module,
        head_weight: torch.Tensor,
        shared_gates: list[torch.Tensor],
        layer_pks: list[dict],
        *,
        num_experts: int = 4,
        hidden: int = 128,
        inter: int = 128,
        hc_count: int = 2,
        expert_scales: str = 'u8',
        trunk_scales: str = 'fp16',
    ):
        self.embed_weight = embed_weight.detach()
        self.mixer = mixer
        for p in self.mixer.parameters():
            p.requires_grad_(False)
        self.head_weight = head_weight.detach()
        self.shared_gates = [g.detach() for g in shared_gates]
        self.layer_pks = layer_pks
        self.n_layers = len(layer_pks)
        self.num_experts = num_experts
        self.hidden = hidden
        self.inter = inter
        self.hc_count = hc_count
        self.expert_scales = expert_scales
        self.trunk_scales = trunk_scales
        self.dev = torch.device('cpu')
        self.dtype = torch.float32
        self.loaded_layers = 0
        self.peak_loaded_layers = 0

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        e = F.embedding(ids.long(), self.embed_weight)
        return e.repeat(1, 1, self.hc_count)

    def load_layer_pk(self, L: int) -> dict:
        return self.layer_pks[L]

    def _build_layer_from_pk(self, L: int, pk: dict) -> TinyLayer:
        layer = TinyLayer(self.num_experts, self.hidden, self.inter, hc_count=self.hc_count)
        with torch.no_grad():
            layer.mlp.shared_gate.weight.copy_(self.shared_gates[L])
            for proj in ('gate_up', 'down'):
                W_full = torch.empty_like(getattr(layer.mlp.experts, proj + '_proj'))
                for k, p in pk.items():
                    if k.startswith(f'experts.{proj}.'):
                        codec = k.split('.')[2]
                        cb = pk.get(f'cb_{proj}_{codec}')
                        W = Q.QT(p, 'cpu', None if cb is None else cb.float(), trainable=False)()
                        W_full[torch.tensor(p['experts'])] = W.float()
                getattr(layer.mlp.experts, proj + '_proj').copy_(W_full)
            for k, p in pk.items():
                if k.startswith(('cb_', 'experts.')):
                    continue
                mname, _, pname = k.rpartition('.')
                mod = layer.get_submodule(mname)
                W = Q.QT(p, 'cpu', trainable=False)()[0]
                setattr(mod, pname, nn.Parameter(W.reshape(getattr(mod, pname).shape).float(), requires_grad=False))
        for p in layer.parameters():
            p.requires_grad_(False)
        layer._bcq_heal_expert_map = H.build_expert_index_map(pk)
        return layer

    def load_layer(
        self,
        L: int,
        layer_log_m: dict[str, torch.Tensor] | None = None,
        *,
        rounded: bool = False,
        clamp_log_m: float = 0.25,
    ):
        self.loaded_layers += 1
        self.peak_loaded_layers = max(self.peak_loaded_layers, self.loaded_layers)
        assert self.loaded_layers == 1, f'expected <=1 layer loaded at a time, got {self.loaded_layers}'
        pk = self.layer_pks[L]
        if rounded and layer_log_m:
            pk = H.apply_log_m_to_layer_pk(
                pk, layer_log_m,
                expert_scales=self.expert_scales,
                trunk_scales=self.trunk_scales,
                clamp_log_m=clamp_log_m,
            )
        return self._build_layer_from_pk(L, pk), pk

    def run_layer(self, layer: TinyLayer, h: torch.Tensor, _ids: torch.Tensor) -> torch.Tensor:
        return layer(h)

    def unload_layer(self, _L: int) -> None:
        self.loaded_layers -= 1

    def load_head(self):
        assert self.loaded_layers == 0, 'head and decoder layer must never coexist!'
        return self.head_weight, self.mixer

    def unload_head(self) -> None:
        pass

    def init_log_m(self, targets: str):
        return [
            H.make_layer_log_m_template(self.layer_pks[L], H.select_target_keys(self.layer_pks[L], targets))
            for L in range(self.n_layers)
        ]


def _make_synthetic_setup(
    *,
    n_layers: int = 3,
    num_experts: int = 4,
    hidden: int = 128,
    inter: int = 128,
    vocab: int = 96,
    hc_count: int = 2,
    scale_jitter: float = 0.0,
    seed: int = 7,
):
    torch.manual_seed(seed)
    embed_w = torch.randn(vocab, hidden) * 0.2
    mixer = nn.Linear(hc_count * hidden, hidden, bias=False)
    head_w = torch.randn(vocab, hidden) * 0.2
    teacher_layers = [TinyLayer(num_experts, hidden, inter, hc_count=hc_count) for _ in range(n_layers)]
    shared_gates = [l.mlp.shared_gate.weight.detach().clone() for l in teacher_layers]
    # Pack quantized student layers (K=128 satisfies BCQ's G=128 group size).
    layer_pks = [
        _pack_layer_qdir(l, L, expert_scales='u8', trunk_scales='fp16', scale_jitter=scale_jitter, seed=seed)
        for L, l in enumerate(teacher_layers)
    ]
    adapter = SyntheticMoEAdapter(
        embed_w, mixer, head_w, shared_gates, layer_pks,
        num_experts=num_experts, hidden=hidden, inter=inter, hc_count=hc_count,
    )
    return teacher_layers, adapter


def _build_teacher_data(
    embed_w: torch.Tensor,
    mixer: nn.Module,
    head_w: torch.Tensor,
    layers: list[TinyLayer],
    ids: torch.Tensor,
    *,
    hc_count: int = 2,
    topk: int = 16,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        h = F.embedding(ids, embed_w).repeat(1, 1, hc_count)
        for layer in layers:
            h = layer(h)
        lg = F.linear(mixer(h), head_w).float()
        lp_full = torch.log_softmax(lg, dim=-1)
        v, i = lp_full.topk(topk, dim=-1)
    if mask is None:
        mask = torch.ones(ids.shape, dtype=torch.bool)
    return {'ids': ids, 'lp': v.float(), 'id': i.int(), 'mask': mask.bool()}


# ======================================================================================
# Tests
# ======================================================================================

def test_chunked_kl_grad_exact() -> None:
    torch.manual_seed(42)
    B, T, hc, Hd, V = 2, 10, 2, 16, 48
    h0 = torch.randn(B, T, hc * Hd, requires_grad=True)
    mixer = nn.Linear(hc * Hd, Hd, bias=False)
    head_w = torch.randn(V, Hd) * 0.3
    teacher_lg = torch.randn(B, T, V)
    lp_full = torch.log_softmax(teacher_lg, dim=-1)

    for case_name, K, temp, use_mask in (
        ('tail_pt_gt_0', 12, 1.0, True),
        ('full_vocab_pt_0', V, 1.0, True),
        ('no_mask', 16, 1.0, False),
        ('temp_1p5', 12, 1.5, True),
    ):
        v, i = lp_full.topk(K, dim=-1)
        mask = torch.ones(B, T, dtype=torch.bool)
        if use_mask:
            mask[:, :2] = False
            mask[1, 7:] = False
        # Reference autograd.
        h_ref = h0.detach().clone().requires_grad_(True)
        x_ref = mixer(h_ref)
        lg_ref = F.linear(x_ref, head_w)
        kl_all = H.sparse_forward_kl(lg_ref.reshape(-1, V), v.reshape(-1, K), i.reshape(-1, K), temperature=temp)
        kl_all = kl_all.reshape(B, T)
        loss_ref = (kl_all * mask.float()).sum() / mask.float().sum()
        g_ref = torch.autograd.grad(loss_ref, h_ref)[0]

        # Chunked analytic gradient.
        g_an, kl_sum, n_tok = H.chunked_sparse_kl_head_grad(
            h0.detach(), head_w, v, i,
            mixer_fn=mixer, score_mask=mask, logit_chunk=3, temperature=temp,
        )
        assert g_an is not None
        assert n_tok == int(mask.sum().item())
        max_g = (g_an - g_ref).abs().max().item()
        max_l = abs(kl_sum / n_tok - loss_ref.item())
        print(f'[test_chunked_kl_grad] {case_name}: loss_diff={max_l:.2e}, grad_max_diff={max_g:.2e}')
        assert max_l < 1e-6, (case_name, max_l)
        assert max_g < 1e-6, (case_name, max_g)


def test_layer_streamed_grad_check() -> None:
    teacher_layers, adapter = _make_synthetic_setup(n_layers=3, seed=11)
    ids = torch.randint(0, 96, (2, 8))
    data = _build_teacher_data(
        adapter.embed_weight, adapter.mixer, adapter.head_weight, teacher_layers, ids, topk=16,
    )
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, 0] = False

    for targets in ('down', 'experts', 'trunk_out', 'all'):
        for init_std in (0.0, 0.06):
            g = torch.Generator().manual_seed(99)
            log_m = adapter.init_log_m(targets)
            if init_std > 0:
                for layer_d in log_m:
                    for k in layer_d:
                        layer_d[k] = (torch.randn(layer_d[k].shape, generator=g) * init_std).clamp(-0.2, 0.2)

            # 1) Layer-streamed checkpointed manual backward.
            adapter.loaded_layers = 0
            adapter.peak_loaded_layers = 0
            kl_s, n_t, grads_stream = H.forward_backward_microbatch(
                adapter, log_m, ids, data['lp'], data['id'], mask,
                clamp_log_m=0.25, logit_chunk=5,
            )
            assert adapter.peak_loaded_layers == 1
            assert adapter.loaded_layers == 0

            # 2) Full-graph PyTorch autograd scaling the actual weight matrix rows (m[:, None] * W_q)!
            ref_leaves = [
                {k: v.detach().clone().requires_grad_(True) for k, v in layer_d.items()}
                for layer_d in log_m
            ]
            h = adapter.embed_ids(ids)
            for L in range(adapter.n_layers):
                pk = adapter.layer_pks[L]
                layer = adapter._build_layer_from_pk(L, pk)
                # Build scaled weights directly (NOT via output hooks!) to verify exact mathematical equivalence.
                exp_row_mults: dict[str, dict[int, torch.Tensor]] = {'gate_up': {}, 'down': {}}
                for k, leaf in ref_leaves[L].items():
                    m = torch.exp(leaf.clamp(-0.25, 0.25))
                    if k.startswith('experts.'):
                        proj = k.split('.')[1]
                        for r, e in enumerate(pk[k]['experts']):
                            exp_row_mults[proj][int(e)] = m[r]
                    else:
                        mname, _, pname = k.rpartition('.')
                        mod = layer.get_submodule(mname)
                        W_new = getattr(mod, pname).detach().clone() * m.squeeze(0).unsqueeze(-1)
                        mod._parameters.pop(pname, None)
                        setattr(mod, pname, W_new)
                for proj in ('gate_up', 'down'):
                    if exp_row_mults[proj]:
                        param = getattr(layer.mlp.experts, proj + '_proj').detach()
                        W_list = [
                            param[e] * exp_row_mults[proj][e].unsqueeze(-1) if e in exp_row_mults[proj] else param[e]
                            for e in range(param.shape[0])
                        ]
                        layer.mlp.experts._parameters.pop(proj + '_proj', None)
                        setattr(layer.mlp.experts, proj + '_proj', torch.stack(W_list, dim=0))
                h = layer(h)
            lg = F.linear(adapter.mixer(h), adapter.head_weight).float()
            kl = H.sparse_forward_kl(lg.reshape(-1, lg.shape[-1]), data['lp'].reshape(-1, 16), data['id'].reshape(-1, 16))
            kl = kl.reshape(ids.shape)
            loss_ref = (kl * mask.float()).sum() / mask.float().sum()
            loss_ref.backward()

            max_diff = 0.0
            for L in range(adapter.n_layers):
                for k in ref_leaves[L]:
                    gr = ref_leaves[L][k].grad
                    gs = grads_stream[L][k]
                    if gr is None:
                        assert torch.all(gs == 0)
                        continue
                    max_diff = max(max_diff, float((gr - gs).abs().max().item()))
            loss_diff = abs(kl_s / n_t - loss_ref.item())
            print(f'[test_grad_check] targets={targets:9s} init={init_std:.2f}: '
                  f'loss_diff={loss_diff:.2e} max_grad_diff={max_diff:.2e}')
            assert loss_diff < 1e-6, (targets, init_std, loss_diff)
            assert max_diff < 1e-5, (targets, init_std, max_diff)


def test_u8_srow_folding_and_pack_roundtrip() -> None:
    torch.manual_seed(0)
    # Include a dead row (all zeros) and normal rows.
    E, R, ng = 3, 16, 4
    raw = torch.rand(E, R, ng) * 0.05 + 0.002
    raw[1, 5, :] = 0.0
    s_u8 = C.u8_scales(raw)
    q0, sr0 = H.decompose_u8_scales(s_u8)
    m = torch.exp((torch.randn(E, R) * 0.1).clamp(-0.25, 0.25))
    s_new, sr_new, q_after = H.fold_row_multiplier_u8(s_u8, m, keep_q=True)
    assert torch.equal(q0, q_after), 'q_g must be strictly frozen'
    assert (sr_new[1, 5] == 0).all() and torch.isfinite(s_new).all()
    assert torch.allclose(C.u8_scales(s_new), s_new, atol=0.0, rtol=0.0), 'u8_scales roundtrip must be bit-exact'

    # Verify bcq_pack.u8_scale_bytes packs identical q_g bytes and only changes s_row f16!
    b0, _ = P.u8_scale_bytes(s_u8[0].numpy(), ng)
    b1, _ = P.u8_scale_bytes(s_new[0].numpy(), ng)
    assert len(b0) == len(b1), '+0 B size invariant violated'
    q_bytes = R * ng
    assert np.array_equal(b0[:q_bytes], b1[:q_bytes]), 'bcq_pack q_g bytes changed!'
    print(f'[test_u8_folding] bit-exact roundtrip ok, q_g frozen, bytes={len(b0)} == {len(b1)} (+0 B)')


def test_healing_convergence_and_f16_rounding() -> None:
    # Introduce real per-row scale bias so healing has a clean, genuine signal to recover.
    teacher_layers, adapter = _make_synthetic_setup(n_layers=3, scale_jitter=0.18, seed=21)
    tr_ids = torch.randint(0, 96, (16, 10))
    va_ids = torch.randint(0, 96, (8, 10))
    tr_data = _build_teacher_data(
        adapter.embed_weight, adapter.mixer, adapter.head_weight, teacher_layers, tr_ids, topk=16,
    )
    va_data = _build_teacher_data(
        adapter.embed_weight, adapter.mixer, adapter.head_weight, teacher_layers, va_ids, topk=16,
    )

    tmp = tempfile.mkdtemp(prefix='bcq_heal_test_')
    try:
        def _emit(ad, out_dir, final_log_m, clamp_log_m):
            os.makedirs(out_dir, exist_ok=True)
            tot_t = tot_r = 0
            max_r = 1.0
            for L in range(ad.n_layers):
                orig = ad.layer_pks[L]
                healed = H.apply_log_m_to_layer_pk(
                    orig, final_log_m[L], expert_scales='u8', trunk_scales='fp16', clamp_log_m=clamp_log_m,
                )
                inv = H.verify_scale_invariants(orig, healed, expert_scales='u8', trunk_scales='fp16')
                tot_t += inv['changed_tensors']
                tot_r += inv['changed_rows']
                max_r = max(max_r, inv['max_srow_ratio'])
                torch.save(healed, os.path.join(out_dir, f'layer{L:02d}.pt'))
            return {'changed_tensors': tot_t, 'changed_rows': tot_r, 'max_srow_ratio': round(max_r, 6)}

        out_dir = os.path.join(tmp, 'healed_out')
        report, final_log_m = H.heal_model(
            adapter, tr_data, va_data,
            targets='experts',
            steps=18,
            batch_rows=4,
            micro_bs=2,
            eval_bs=4,
            eval_every=6,
            lr_max=3e-2,
            lr_min=3e-3,
            warmup_steps=2,
            weight_decay=0.0,
            clamp_log_m=0.25,
            logit_chunk=16,
            out_dir=out_dir,
            emit_fn=_emit,
            verbose=False,
        )
        print(f'[test_convergence] val KL: {report["b0_val_kl"]:.6f} -> {report["best_val_kl"]:.6f} '
              f'({report["val_kl_delta_pct"]:+.2f}%, best_step={report["best_step"]}, alpha={report["best_alpha"]}, '
              f'changed_rows={report["emit_stats"]["changed_rows"]})')
        assert report['ok'] and not report['rolled_back'] and report['emitted']
        assert report['best_val_kl'] < report['b0_val_kl']
        assert os.path.exists(os.path.join(out_dir, 'heal_report.json'))
        # Re-load emitted healed checkpoint from disk and verify exact rounded KL matches report!
        healed_pks = [torch.load(os.path.join(out_dir, f'layer{L:02d}.pt'), map_location='cpu') for L in range(3)]
        ad_healed = SyntheticMoEAdapter(
            adapter.embed_weight, adapter.mixer, adapter.head_weight, adapter.shared_gates, healed_pks,
        )
        kl_disk = H.evaluate_kl_rounded(ad_healed, va_data, None, eval_bs=4, logit_chunk=16)
        assert abs(kl_disk - report['best_val_kl']) < 1e-5, (kl_disk, report['best_val_kl'])
        print(f'[test_convergence] reloaded disk healed KL={kl_disk:.6f} matches report')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_guard_and_rollback() -> None:
    teacher_layers, adapter = _make_synthetic_setup(n_layers=3, scale_jitter=0.18, seed=31)
    tr_ids = torch.randint(0, 96, (12, 8))
    va_ids = torch.randint(0, 96, (6, 8))
    tr_data = _build_teacher_data(
        adapter.embed_weight, adapter.mixer, adapter.head_weight, teacher_layers, tr_ids, topk=16,
    )
    va_data = _build_teacher_data(
        adapter.embed_weight, adapter.mixer, adapter.head_weight, teacher_layers, va_ids, topk=16,
    )
    # 1) Force rollback when held-out KL cannot meet min_improve threshold.
    tmp = tempfile.mkdtemp(prefix='bcq_heal_rb_')
    try:
        out_rb = os.path.join(tmp, 'should_not_emit')
        emitted_flag = []
        report, final_log_m = H.heal_model(
            adapter, tr_data, va_data,
            targets='down',
            steps=6,
            batch_rows=4,
            micro_bs=2,
            eval_bs=3,
            eval_every=3,
            lr_max=1e-2,
            lr_min=1e-3,
            warmup_steps=1,
            min_improve=10.0,  # impossible improvement -> must rollback!
            out_dir=out_rb,
            emit_fn=lambda *a: (emitted_flag.append(1) or {}),
            verbose=False,
        )
        assert report['rolled_back'] and not report['emitted'] and not emitted_flag
        assert not os.path.exists(out_rb)
        assert all(torch.all(v == 0) for ld in final_log_m for v in ld.values())
        print('[test_rollback] min_improve rollback ok (refused to emit)')

        # 2) Guard regression rollback: use contradictory teacher logits on guard set.
        gd_data = {
            'ids': va_data['ids'],
            'lp': torch.log_softmax(-torch.randn(6, 8, 96), dim=-1).topk(16, dim=-1).values,
            'id': torch.arange(16).view(1, 1, 16).expand(6, 8, 16).int().contiguous(),
            'mask': torch.ones(6, 8, dtype=torch.bool),
        }
        # Deliberately pass a tight guard limit and verify guard stays enforced (never worsens beyond limit).
        report_g, _ = H.heal_model(
            adapter, tr_data, va_data,
            guard_data=gd_data,
            targets='down',
            steps=6,
            batch_rows=4,
            micro_bs=2,
            eval_bs=3,
            eval_every=3,
            lr_max=5e-2,
            lr_min=1e-2,
            warmup_steps=1,
            guard_max_regress_pct=0.0,
            out_dir=os.path.join(tmp, 'guard_out'),
            emit_fn=lambda *a: {'changed_tensors': 1, 'changed_rows': 1, 'max_srow_ratio': 1.0},
            verbose=False,
        )
        assert report_g['guard_best_kl'] <= report_g['guard_b0_kl'] + 1e-6
        print(f'[test_rollback] guard check ok: guard {report_g["guard_b0_kl"]:.5f} -> '
              f'{report_g["guard_best_kl"]:.5f} (rolled_back={report_g["rolled_back"]}, '
              f'rejected_steps={report_g["guard_rejected_steps"]})')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bcqref_loader() -> None:
    tmp = tempfile.mkdtemp(prefix='bcq_ref_test_')
    try:
        tok_p = os.path.join(tmp, 'tok.bin')
        ref_p = os.path.join(tmp, 'ref.bin')
        n, ctx, first, K, V = 2, 6, 2, 4, 32
        toks = np.arange(n * ctx, dtype=np.int32).reshape(n, ctx) % V
        with open(tok_p, 'wb') as f:
            f.write(b'BCQTOK1\0' + struct.pack('<3i', n, ctx, first) + toks.tobytes())
        N = n * (ctx - first)
        ids_ref = np.tile(np.arange(K, dtype=np.int32), (N, 1))
        lp_ref = np.tile(np.array([-0.5, -1.5, -2.5, -3.5], dtype=np.float32), (N, 1))
        lt_ref = np.full((N, 1), -2.0, dtype=np.float32)
        with open(ref_p, 'wb') as f:
            f.write(b'BCQREF1\0' + struct.pack('<3i', K, V, N))
            f.write(np.concatenate([ids_ref.view(np.uint8), lp_ref.view(np.uint8), lt_ref.view(np.uint8)], 1).tobytes())
        ds = H.load_bcqref_teacher(tok_p, ref_p, topk=3)
        assert ds['ids'].shape == (n, ctx)
        assert ds['lp'].shape == (n, ctx, 3)
        assert ds['id'].shape == (n, ctx, 3)
        assert int(ds['mask'].sum().item()) == N
        assert bool(ds['mask'][:, 0].any().item()) is False
        assert bool(ds['mask'][:, first - 1:ctx - 1].all().item()) is True
        assert torch.allclose(ds['lp'][0, first - 1], torch.tensor([-0.5, -1.5, -2.5]))
        print('[test_bcqref_loader] ok')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def print_vram_budget() -> None:
    print('\n=== Qwen4-35B-A3B RTX 3080 10 GB Peak-VRAM & Host-RAM Budget ===')
    for targets, dtype_bytes in (('down', 4), ('experts', 4), ('trunk_out', 4), ('all', 4), ('down', 2)):
        b = H.estimate_qwen4_vram_budget(
            targets=targets, dtype_bytes=dtype_bytes, boundary_bytes=4, seq_len=512, micro_bs=1, logit_chunk=128,
        )
        print(
            f"  targets={targets:9s} dt={'fp32' if dtype_bytes == 4 else 'bf16'}: "
            f"layer_phase={b['gpu_layer_phase_gib']:.3f} GiB (w={b['gpu_one_layer_weights_gib']:.3f}, "
            f"act={b['gpu_one_layer_acts_gib']:.3f}, log_m={b['gpu_one_layer_log_m_mib']:.2f} MiB), "
            f"head_phase={b['gpu_head_phase_gib']:.3f} GiB, "
            f"PEAK_VRAM={b['gpu_peak_vram_gib']:.3f} GiB (10GB_ok={b['fits_10gb_rtx3080']}), "
            f"CPU_ws={b['cpu_working_set_gib']:.3f} GiB (adam={b['cpu_master_plus_adam_mib']:.1f} MiB, "
            f"bnd={b['cpu_boundaries_mib']:.1f} MiB)"
        )
        assert b['fits_10gb_rtx3080'], f'Budget exceeded 10 GB for {targets}!'


if __name__ == '__main__':
    test_chunked_kl_grad_exact()
    test_layer_streamed_grad_check()
    test_u8_srow_folding_and_pack_roundtrip()
    test_healing_convergence_and_f16_rounding()
    test_guard_and_rollback()
    test_bcqref_loader()
    print_vram_budget()
    print('\nALL bcq_heal TESTS PASSED')
