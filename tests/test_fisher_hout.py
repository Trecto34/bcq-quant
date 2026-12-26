#!/usr/bin/env python3
"""CPU-only unit tests for Upgrade #4: 1-bwd diagonal H_out empirical Fisher + P3 allocator.

Run: ~/bcq/.venv/bin/python tests/test_fisher_hout.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'code'))

import bcq_codecs as C  # noqa: E402
import bcq_fisher as BF  # noqa: E402
import bcq_quant as Q  # noqa: E402


# ======================================================================================
# Tiny synthetic 3-layer MoE model matching Qwen4's expert & mixer interface
# ======================================================================================

class TinyExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, 2 * inter_size, hidden_size) * 0.2
        )
        self.down_proj = nn.Parameter(
            torch.randn(num_experts, hidden_size, inter_size) * 0.2
        )
        self.act_fn = F.silu

    def forward(
        self,
        hidden: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        record_dict: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        out = hidden.new_zeros(hidden.shape)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok_all = order // top_k_index.shape[1]
        kpos_all = order % top_k_index.shape[1]
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            tok, kp = tok_all[start:start + n], kpos_all[start:start + n]
            start += n
            x = hidden[tok]
            y_gu = F.linear(x, self.gate_up_proj[e])
            g, u = y_gu.chunk(2, dim=-1)
            a = self.act_fn(g) * u
            w = top_k_weights[tok, kp]
            y_dn = F.linear(a, self.down_proj[e])
            if record_dict is not None:
                y_gu.retain_grad()
                y_dn.retain_grad()
                record_dict['gu'].append((e, y_gu, x.detach()))
                record_dict['dn'].append((e, y_dn, a.detach()))
                record_dict['w'].append((e, w.detach(), tok.detach()))
            out = out.index_add(0, tok, (y_dn * w[:, None]).to(out.dtype))
        return out


class TinyMLP(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter_size: int, top_k: int = 2) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = TinyExperts(num_experts, hidden_size, inter_size)

    def forward(
        self,
        x: torch.Tensor,
        record_dict: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        probs = F.softmax(self.gate(flat), dim=-1)
        topk_w, topk_i = torch.topk(probs, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if record_dict is None:
            out = self.experts(flat, topk_i, topk_w)
        else:
            out = self.experts(flat, topk_i, topk_w, record_dict=record_dict)
        return out.reshape(orig_shape)


class TinyCausalAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(x), self.k(x), self.v(x)
        # Single-head causal scaled dot-product attention for exact deterministic CPU math.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(out)


class TinyMoELayer(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter_size: int, top_k: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size)
        self.self_attn = TinyCausalAttn(hidden_size)
        self.norm2 = nn.RMSNorm(hidden_size)
        self.mlp = TinyMLP(num_experts, hidden_size, inter_size, top_k=top_k)

    def forward(
        self,
        h: torch.Tensor,
        record_dict: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        h = h + self.self_attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h), record_dict=record_dict)
        return h


class TinyMoELM(nn.Module):
    def __init__(
        self,
        n_layers: int = 3,
        num_experts: int = 4,
        hidden_size: int = 32,
        inter_size: int = 16,
        vocab_size: int = 64,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [TinyMoELayer(num_experts, hidden_size, inter_size, top_k=top_k) for _ in range(n_layers)]
        )
        self.mixer = nn.Sequential(nn.RMSNorm(hidden_size), nn.Linear(hidden_size, hidden_size, bias=False))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def _reference_full_graph_fisher(
    model: TinyMoELM,
    ids: torch.Tensor,
    loss_mode: str = 'ce',
    ref_top64: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[int, dict[str, torch.Tensor]], int, float]:
    """Ground-truth full-graph PyTorch autograd empirical Fisher across all layers."""
    model.zero_grad(set_to_none=True)
    recs = {L: {'gu': [], 'dn': [], 'w': []} for L in range(model.n_layers)}
    h = model.embed(ids)
    for L in range(model.n_layers):
        h = model.layers[L](h, record_dict=recs[L])
    x = model.mixer(h)
    lg = model.lm_head(x[:, :-1, :]).float()
    labels = ids[:, 1:].long()
    n_tok = int(labels.numel())
    if loss_mode == 'ce':
        loss = F.cross_entropy(lg.reshape(-1, model.vocab_size), labels.reshape(-1), reduction='sum')
    elif loss_mode == 'kl':
        assert ref_top64 is not None
        lp_ref = ref_top64['lp'].float()
        id_ref = ref_top64['id'].long()
        ls = torch.log_softmax(lg, dim=-1)
        q = ls.gather(-1, id_ref).exp()
        p = lp_ref.exp()
        pt = (1.0 - p.sum(-1)).clamp_min(1e-10)
        qt = (1.0 - q.sum(-1)).clamp_min(1e-10)
        loss = ((p * (lp_ref - ls.gather(-1, id_ref))).sum(-1) + pt * (pt.log() - qt.log())).sum()
    else:
        raise ValueError(loss_mode)
    loss.backward()

    E, Hd, I = model.num_experts, model.hidden_size, model.inter_size
    out: dict[int, dict[str, torch.Tensor]] = {}
    for L in range(model.n_layers):
        g2_gu = torch.zeros(E, 2 * I, dtype=torch.float64)
        g2_dn = torch.zeros(E, Hd, dtype=torch.float64)
        xgu = torch.zeros(E, Hd, dtype=torch.float64)
        xdn = torch.zeros(E, I, dtype=torch.float64)
        cnt = torch.zeros(E, dtype=torch.float64)
        mass = torch.zeros(E, dtype=torch.float64)
        w2_sum = torch.zeros(E, dtype=torch.float64)
        for e, y_gu, x_e in recs[L]['gu']:
            assert y_gu.grad is not None
            g2_gu[e] += y_gu.grad.double().pow(2).sum(0)
            xgu[e] += x_e.double().pow(2).sum(0)
            cnt[e] += x_e.shape[0]
        for e, y_dn, a_e in recs[L]['dn']:
            assert y_dn.grad is not None
            g2_dn[e] += y_dn.grad.double().pow(2).sum(0)
            xdn[e] += a_e.double().pow(2).sum(0)
        for e, w_e, _ in recs[L]['w']:
            wf = w_e.double()
            mass[e] += wf.sum()
            w2_sum[e] += wf.pow(2).sum()

        ex = model.layers[L].mlp.experts
        cs = cnt.clamp_min(1.0)
        sc_gu = BF.compute_expert_fisher_scores(g2_gu, xgu / cs[:, None], ex.gate_up_proj, cnt, w2_sum, n_tok)
        sc_dn = BF.compute_expert_fisher_scores(g2_dn, xdn / cs[:, None], ex.down_proj, cnt, w2_sum, n_tok)
        out[L] = {
            'g2_gu': g2_gu,
            'g2_dn': g2_dn,
            'cnt': cnt,
            'mass': mass,
            'w2_sum': w2_sum,
            'F_gu': sc_gu['F_tot'],
            'F_dn': sc_dn['F_tot'],
            'F_gu_cond': sc_gu['F_cond'],
            'F_dn_cond': sc_dn['F_cond'],
        }
    return out, n_tok, float(loss.detach().item())


def _run_streamed(
    model: TinyMoELM,
    ids: torch.Tensor,
    *,
    use_checkpoint: bool = False,
    spill: bool = False,
    bs: int = 1,
    tchunk: int = 3,
    loss_mode: str = 'ce',
    ref_top64: dict[str, torch.Tensor] | None = None,
) -> dict:
    loaded: list[int] = []

    def load_layer(L: int) -> nn.Module:
        loaded.append(L)
        return model.layers[L]

    def unload_layer(L: int) -> None:
        loaded.remove(L)

    res = BF.collect_fisher_hout(
        n_layers=model.n_layers,
        num_experts=model.num_experts,
        hidden_size=model.hidden_size,
        inter_size=model.inter_size,
        ids=ids,
        embed_fn=model.embed,
        load_layer_fn=load_layer,
        unload_layer_fn=unload_layer,
        run_layer_fn=lambda layer, h, _ids: layer(h),
        get_head_fn=lambda: model.lm_head.weight,
        release_head_fn=lambda: None,
        mixer_fn=model.mixer,
        dev='cpu',
        bs=bs,
        tchunk=tchunk,
        save_dtype=torch.float32,
        use_checkpoint=use_checkpoint,
        spill=spill,
        loss_mode=loss_mode,
        ref_top64=ref_top64,
        verbose=False,
    )
    assert loaded == [], f'unreleased layers: {loaded}'
    return res


def test_exactness_vs_full_graph_autograd() -> None:
    torch.manual_seed(42)
    model = TinyMoELM(n_layers=3, num_experts=4, hidden_size=32, inter_size=16, vocab_size=64, top_k=2)
    ids = torch.randint(0, 64, (3, 9))

    ref, n_tok_ref, loss_ref = _reference_full_graph_fisher(model, ids, loss_mode='ce')

    for cfg_name, kw in (
        ('plain_bs1', dict(use_checkpoint=False, spill=False, bs=1, tchunk=3)),
        ('ckpt_spill_bs2', dict(use_checkpoint=True, spill=True, bs=2, tchunk=4)),
    ):
        got = _run_streamed(model, ids, **kw)
        assert got['meta']['n_tok'] == n_tok_ref
        assert abs(got['meta']['total_loss'] - loss_ref) < 1e-5, (cfg_name, got['meta']['total_loss'], loss_ref)
        for L in range(model.n_layers):
            gl = got['layers'][L]
            rl = ref[L]
            for k in ('g2_gu', 'g2_dn'):
                diff = (gl[k].double() - rl[k].double()).abs().max().item()
                assert diff < 1e-5, f'{cfg_name} L{L} {k}: max abs diff {diff:.3e}'
                # Per-hit mean E[(dL/dy)^2 | e]
                cs = rl['cnt'].clamp_min(1.0)[:, None]
                diff_m = (gl[k].double() / cs - rl[k].double() / cs).abs().max().item()
                assert diff_m < 1e-5, f'{cfg_name} L{L} {k}_mean: max abs diff {diff_m:.3e}'
            for k in ('cnt', 'mass', 'w2_sum', 'F_gu', 'F_dn', 'F_gu_cond', 'F_dn_cond'):
                diff = (gl[k].double() - rl[k].double()).abs().max().item()
                assert diff < 1e-5, f'{cfg_name} L{L} {k}: max abs diff {diff:.3e}'
            # Verify parameter grads were NOT accumulated (0 parameter grad buffers).
            for p in model.layers[L].parameters():
                assert not p.requires_grad, f'{cfg_name} L{L}: param unexpectedly requires_grad'
    print('  [PASS] exactness vs full-graph autograd (plain & ckpt+spill) < 1e-5')


def test_exactness_kl_mode() -> None:
    torch.manual_seed(7)
    model = TinyMoELM(n_layers=3, num_experts=4, hidden_size=32, inter_size=16, vocab_size=64, top_k=2)
    ids = torch.randint(0, 64, (2, 7))
    # Build synthetic teacher top-16 log-probs.
    with torch.no_grad():
        logits_t = torch.randn(2, 6, 64)
        lp, idx = torch.log_softmax(logits_t, dim=-1).topk(16, dim=-1)
    ref_top64 = {'lp': lp, 'id': idx}
    ref, n_tok_ref, loss_ref = _reference_full_graph_fisher(model, ids, loss_mode='kl', ref_top64=ref_top64)
    got = _run_streamed(model, ids, use_checkpoint=False, bs=1, tchunk=2, loss_mode='kl', ref_top64=ref_top64)
    assert got['meta']['n_tok'] == n_tok_ref
    assert abs(got['meta']['total_loss'] - loss_ref) < 1e-5
    for L in range(model.n_layers):
        for k in ('g2_gu', 'g2_dn', 'F_gu', 'F_dn'):
            diff = (got['layers'][L][k].double() - ref[L][k].double()).abs().max().item()
            assert diff < 1e-5, f'kl L{L} {k}: max abs diff {diff:.3e}'
    print('  [PASS] exactness KL mode vs full-graph autograd < 1e-5')


def test_no_double_counting_scaling() -> None:
    torch.manual_seed(11)
    E, R, K = 4, 16, 12
    g2 = torch.rand(E, R, dtype=torch.float64) + 0.5
    ex2 = torch.rand(E, K, dtype=torch.float64) + 0.5
    W = torch.randn(E, R, K, dtype=torch.float64) * 0.3
    cnt = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float64)
    w_base = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    w2_sum = cnt * w_base.pow(2)
    n_tok = 100

    base = BF.compute_expert_fisher_scores(g2, ex2, W, cnt, w2_sum, n_tok)

    # 1) Scale expert 0 routing frequency by c = 5 (g2, cnt, w2_sum all scale by 5; ex2 stays E[x^2|e]).
    c = 5.0
    g2_f = g2.clone(); g2_f[0] *= c
    cnt_f = cnt.clone(); cnt_f[0] *= c
    w2_f = w2_sum.clone(); w2_f[0] *= c
    sc_f = BF.compute_expert_fisher_scores(g2_f, ex2, W, cnt_f, w2_f, n_tok)
    assert abs(sc_f['F_tot'][0].item() / base['F_tot'][0].item() - c) < 1e-12, 'F_tot must scale linearly with cnt!'
    assert abs(sc_f['F_cond'][0].item() / base['F_cond'][0].item() - 1.0) < 1e-12, 'F_cond must be invariant to cnt!'
    assert abs(sc_f['sens_unw'][0].item() / base['sens_unw'][0].item() - 1.0) < 1e-12, 'sens_unw must be invariant to cnt!'

    # 2) Scale expert 0 output gradient by s = 3 (g2 scales by s^2 = 9; cnt & w2_sum fixed).
    s = 3.0
    g2_g = g2.clone(); g2_g[0] *= s * s
    sc_g = BF.compute_expert_fisher_scores(g2_g, ex2, W, cnt, w2_sum, n_tok)
    for k in ('F_tot', 'F_cond', 'sens_unw', 'g2_eff'):
        ratio = sc_g[k][0].item() / base[k][0].item()
        assert abs(ratio - s * s) < 1e-12, f'{k} must scale by s^2={s*s}, got {ratio}'

    # 3) Scale expert 0 routing weight w by r = 2 (g2 and w2_sum scale by r^2 = 4; cnt fixed).
    r = 2.0
    g2_w = g2.clone(); g2_w[0] *= r * r
    w2_w = w2_sum.clone(); w2_w[0] *= r * r
    sc_w = BF.compute_expert_fisher_scores(g2_w, ex2, W, cnt, w2_w, n_tok)
    assert abs(sc_w['F_tot'][0].item() / base['F_tot'][0].item() - r * r) < 1e-12
    assert abs(sc_w['F_cond'][0].item() / base['F_cond'][0].item() - r * r) < 1e-12
    assert abs(sc_w['sens_unw'][0].item() / base['sens_unw'][0].item() - 1.0) < 1e-12, 'sens_unw must strip w^2!'

    # 4) Empirical-Bayes shrinkage sanity.
    eb = BF.shrink_fisher_eb(torch.tensor([10.0, 2.0, 2.0, 2.0]), torch.tensor([1.0, 1000.0, 1000.0, 1000.0]), k0=64.0)
    assert eb[0] < 5.0 and eb[0] > 4.0, f'rare spike should shrink toward active mean (4.0), got {eb[0]}'
    assert abs(eb[1].item() - 2.119) < 0.02, f'high-hit expert should barely move, got {eb[1]}'
    eb_zero = BF.shrink_fisher_eb(torch.tensor([100.0, 2.0]), torch.tensor([0.0, 50.0]), k0=16.0)
    assert abs(eb_zero[0].item() - 2.0) < 1e-12, 'zero-hit expert should shrink to active mean'
    print('  [PASS] no double-counting scaling (cnt, g^2, w^2) & EB shrinkage exact')


def _make_alloc_fixture(tmpdir: str, n_layers: int = 3, E: int = 8, Hd: int = 256, I: int = 128):
    os.makedirs(os.path.join(tmpdir, 'stats'), exist_ok=True)
    # Build P1 stats where expert 0 has HUGE forward mass*imp, expert 7 has TINY forward mass*imp.
    mass_base = torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1], dtype=torch.float32)
    imp_base = torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1], dtype=torch.float32)
    mass_d = torch.stack([mass_base, mass_base * 0.5])  # 2 domains
    cnt_base = torch.full((E,), 10.0, dtype=torch.float32)
    for L in range(n_layers):
        torch.save({
            'mass': mass_base.clone(),
            'mass_d': mass_d.clone(),
            'cnt': cnt_base.clone(),
            'xgu': torch.ones(E, Hd, dtype=torch.float32) * 10.0,
            'xdn': torch.ones(E, I, dtype=torch.float32) * 10.0,
            'imp_gu': imp_base.clone(),
            'imp_dn': imp_base.clone(),
        }, os.path.join(tmpdir, 'stats', f'layer{L:02d}.pt'))

    # Build Fisher file where expert 7 has HUGE output gradient sensitivity and expert 0 has TINY.
    # Also make layer 2 have 100x higher Fisher energy than layer 0 for cross-layer norm test.
    f_scores = torch.tensor([0.05, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0], dtype=torch.float32)
    w2_sum = torch.full((E,), 2.5, dtype=torch.float32)
    layer_scale = {0: 0.1, 1: 1.0, 2: 100.0}
    fisher_layers = {}
    for L in range(n_layers):
        sc = layer_scale[L]
        ft = f_scores * sc
        fc = ft * 10.0
        su = fc / (w2_sum / cnt_base)
        fisher_layers[L] = {
            'g2_gu': torch.ones(E, 2 * I),
            'g2_dn': torch.ones(E, Hd),
            'cnt': cnt_base.clone(),
            'mass': mass_base.clone(),
            'w2_sum': w2_sum.clone(),
            'F_gu': ft.clone(),
            'F_dn': ft.clone(),
            'F_gu_cond': fc.clone(),
            'F_dn_cond': fc.clone(),
            'sens_gu_unw': su.clone(),
            'sens_dn_unw': su.clone(),
        }
    fpath = os.path.join(tmpdir, 'fisher_hout.pt')
    torch.save({'meta': {'format': 'bcq-fisher-hout/1', 'n_tok': 100, 'loss_mode': 'ce'},
                'layers': fisher_layers}, fpath)
    return fpath


def _run_alloc(tmpdir: str, name: str, **overrides) -> dict:
    defaults = dict(
        work=tmpdir, name=name, bpw=2.67, ladder='pv2,pv25,pv3,nf4b', scales='u8',
        lam=None, alpha=1.0, casa=False, casa_max_kappa=100.0,
        mixquant_tail=False, min_layer_bpw=2.5, max_low_frac=0.6, min_high_frac=0.01,
        resident_base_json=None,
        fisher_hout=None, fisher_power=1.0, fisher_norm='p2', fisher_eb_k0=0.0,
    )
    defaults.update(overrides)
    Q.cmd_alloc(types.SimpleNamespace(**defaults))
    return json.load(open(os.path.join(tmpdir, f'{name}.json')))


def test_allocator_integration() -> None:
    rank = {'pv2': 0, 'pv25': 1, 'pv3': 2, 'nf4b': 3}
    with tempfile.TemporaryDirectory() as tmp:
        fpath = _make_alloc_fixture(tmp)

        # 1) Omitting --fisher-hout stays 100% bit-identical across runs and records sensitivity='scalar'.
        base1 = _run_alloc(tmp, 'base1')
        base2 = _run_alloc(tmp, 'base2')
        assert base1['layers'] == base2['layers']
        assert base1['sensitivity'] == 'scalar'
        assert base1.get('fisher_hout_path') is None
        # Baseline gives expert 0 the highest codec and expert 7 the lowest codec.
        assert rank[base1['layers']['0']['gate_up'][0]] > rank[base1['layers']['0']['gate_up'][7]]

        # 2) Passing --fisher-hout shifts bits from expert 0 -> expert 7 at fixed byte budget!
        fp2 = _run_alloc(tmp, 'fisher_p2', fisher_hout=fpath, fisher_power=1.0, fisher_norm='p2')
        assert fp2['sensitivity'] == 'fisher_hout'
        assert abs(fp2['bpw_experts'] - base1['bpw_experts']) < 0.05
        assert fp2['bpw_experts'] <= 2.67 + 1e-6
        assert rank[fp2['layers']['0']['gate_up'][7]] > rank[fp2['layers']['0']['gate_up'][0]], fp2['layers']['0']
        assert rank[fp2['layers']['1']['down'][7]] > rank[fp2['layers']['1']['down'][0]], fp2['layers']['1']

        # 3) --fisher-norm fisher allocates globally across layers (Layer 2 >> Layer 0);
        #    --fisher-norm p2 preserves balanced P2 per-layer KLD budgets (same high_count across
        #    layers; any small bpw diff is purely discrete greedy tie-breaking at budget cutoff).
        ff = _run_alloc(tmp, 'fisher_global', fisher_hout=fpath, fisher_power=1.0, fisher_norm='fisher')
        ff_spread = ff['layer_metrics']['2']['bpw'] - ff['layer_metrics']['0']['bpw']
        fp2_spread = abs(fp2['layer_metrics']['2']['bpw'] - fp2['layer_metrics']['0']['bpw'])
        assert ff_spread > 0.5, ff['layer_metrics']
        assert fp2['layer_metrics']['0']['high_count'] == fp2['layer_metrics']['2']['high_count'], fp2['layer_metrics']
        assert fp2_spread < ff_spread * 0.5, (fp2_spread, ff_spread, fp2['layer_metrics'])

        # 4) --fisher-power 0.0 gives uniform expert sensitivity (no special boost to expert 7).
        fp0 = _run_alloc(tmp, 'fisher_p0', fisher_hout=fpath, fisher_power=0.0, fisher_norm='p2')
        assert rank[fp0['layers']['0']['gate_up'][7]] <= rank[fp2['layers']['0']['gate_up'][7]]
        fp05 = _run_alloc(tmp, 'fisher_p05', fisher_hout=fpath, fisher_power=0.5, fisher_norm='fisher')
        spread_1 = ff['layer_metrics']['2']['bpw'] - ff['layer_metrics']['0']['bpw']
        spread_05 = fp05['layer_metrics']['2']['bpw'] - fp05['layer_metrics']['0']['bpw']
        assert spread_05 < spread_1, (spread_05, spread_1)

        # 5) Allocator pooled mode must IGNORE stats['mass'] (no double-counting!).
        with tempfile.TemporaryDirectory() as tmp2:
            fpath2 = _make_alloc_fixture(tmp2)
            for L in range(3):
                sp = os.path.join(tmp2, 'stats', f'layer{L:02d}.pt')
                d = torch.load(sp)
                d['mass'][0] *= 1000.0  # massively inflate forward mass on expert 0
                torch.save(d, sp)
            fp2_inflated = _run_alloc(tmp2, 'fisher_p2_inf', fisher_hout=fpath2, fisher_power=1.0, fisher_norm='p2')
            assert fp2_inflated['layers'] == fp2['layers'], 'pooled fisher mode must not double-count stats[mass]!'

        # 6) Allocator domain-max mode (--lam) uses sens_unw: invariant to routing-weight scaling in g2/w2_sum.
        fdom1 = _run_alloc(tmp, 'fisher_dom1', fisher_hout=fpath, lam=0.6, alpha=0.7, fisher_power=1.0)
        fd = torch.load(fpath)
        for L in range(3):
            # Inflate expert 0's w^2 by 100x inside F_cond & w2_sum; sens_unw stays unchanged!
            fd['layers'][L]['F_gu_cond'][0] *= 100.0
            fd['layers'][L]['F_dn_cond'][0] *= 100.0
            fd['layers'][L]['w2_sum'][0] *= 100.0
        fpath_w = os.path.join(tmp, 'fisher_w_scaled.pt')
        torch.save(fd, fpath_w)
        fdom2 = _run_alloc(tmp, 'fisher_dom2', fisher_hout=fpath_w, lam=0.6, alpha=0.7, fisher_power=1.0)
        assert fdom1['layers'] == fdom2['layers'], 'domain-max mode must use routing-weight-free sens_unw!'

        # 7) CLI parser smoke test: flags exist and default cleanly.
        got = {}
        Q.cmd_alloc = lambda a: got.update(vars(a))
        sys.argv = ['bcq_quant.py', 'alloc', '--fisher-hout', fpath, '--fisher-power', '0.5', '--fisher-norm', 'fisher']
        Q.main()
        assert (got['fisher_hout'], got['fisher_power'], got['fisher_norm'], got['fisher_eb_k0']) == (
            fpath, 0.5, 'fisher', 0.0
        )

    print('  [PASS] allocator integration (bit-identical default, bit shift, p2 vs fisher, power, no double-count)')


def main() -> None:
    print('Running test_fisher_hout.py ...')
    test_exactness_vs_full_graph_autograd()
    test_exactness_kl_mode()
    test_no_double_counting_scaling()
    test_allocator_integration()
    print('ALL fisher_hout tests OK')


if __name__ == '__main__':
    main()
