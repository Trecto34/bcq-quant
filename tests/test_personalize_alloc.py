"""CPU-only unit tests for PreonStar --expert-profile personalized allocation.

Run:
  ~/bcq/.venv/bin/python tests/test_personalize_alloc.py
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import types

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CODE_DIR = os.path.join(REPO_ROOT, 'code')
sys.path.insert(0, CODE_DIR)

import bcq_codecs as C  # noqa: E402
import bcq_personalize as P  # noqa: E402
import bcq_quant as Q  # noqa: E402


def _make_preonstar_v1(n_layer, n_expert, layer_masses, layer_hits=None, enabled=True,
                       fmt_version=1, include_mtp=False, model='qwen4-35b-a3b', n_expert_used=8):
    layers = []
    total_tokens = 0
    for L in range(n_layer):
        rt = 100
        total_tokens += rt
        experts = []
        for e in range(n_expert):
            m = float(layer_masses[L][e])
            h = float(layer_hits[L][e]) if layer_hits is not None else (int(m > 0) * 10)
            experts.append({'id': e, 'hits': h, 'mass': m})
        layers.append({'layer': L, 'routed_tokens': rt, 'experts': experts})
    if include_mtp:
        layers.append({
            'layer': n_layer,
            'role': 'mtp_draft_head',
            'routed_tokens': 25,
            'experts': [{'id': e, 'hits': 1, 'mass': 1.0} for e in range(n_expert)],
        })
    return {
        'format': 'p36-expert-profile',
        'format_version': fmt_version,
        'enabled': enabled,
        'model': model,
        'n_layer': n_layer,
        'n_expert': n_expert,
        'n_expert_used': n_expert_used,
        'total_routed_tokens': total_tokens,
        'total_routed_slots': total_tokens * n_expert_used,
        'layers': layers,
    }


def _write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)
    return path


def _make_synthetic_stats(work_dir, n_layers=4, E=16, D=3, seed=42):
    os.makedirs(os.path.join(work_dir, 'stats'), exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    for L in range(n_layers):
        # skewed general routing mass: experts 0..3 hot, rest warm/cold
        base = torch.linspace(10.0, 0.2, E, dtype=torch.float64)
        noise = torch.rand(E, generator=g, dtype=torch.float64) * 0.2
        mass = (base + noise).float()
        # per-domain mass_d [D, E]
        mass_d = torch.zeros(D, E, dtype=torch.float64)
        for d in range(D):
            w = base.clone()
            w[d * 2:(d + 1) * 2] *= 1.5
            mass_d[d] = w
        cnt = (mass * 50.0).clamp_min(1.0).float()
        imp_gu = torch.full((E,), 1.0, dtype=torch.float32) + torch.rand(E, generator=g) * 0.05
        imp_dn = torch.full((E,), 1.0, dtype=torch.float32) + torch.rand(E, generator=g) * 0.05
        xgu = torch.rand(E, 8, generator=g) * cnt[:, None] + 0.01
        xdn = torch.rand(E, 8, generator=g) * cnt[:, None] + 0.01
        torch.save({
            'mass': mass,
            'mass_d': mass_d.float(),
            'cnt': cnt,
            'xgu': xgu,
            'xdn': xdn,
            'imp_gu': imp_gu,
            'imp_dn': imp_dn,
        }, os.path.join(work_dir, 'stats', f'layer{L:02d}.pt'))


def _alloc_args(work, name='test_alloc', bpw=2.836164, ladder='pv2,pv25,pv3,nf4b', scales='u8',
                lam=0.6, alpha=0.7, casa=False, casa_max_kappa=100.0, mixquant_tail=False,
                min_layer_bpw=2.50, max_low_frac=0.60, min_high_frac=0.01,
                resident_base_json=None, expert_profile=None, profile_bcq_json=None,
                profile_alpha=0.5, reserve_floor=0.25):
    return argparse.Namespace(
        work=work, name=name, bpw=bpw, ladder=ladder, scales=scales,
        lam=lam, alpha=alpha, casa=casa, casa_max_kappa=casa_max_kappa,
        mixquant_tail=mixquant_tail, min_layer_bpw=min_layer_bpw,
        max_low_frac=max_low_frac, min_high_frac=min_high_frac,
        resident_base_json=resident_base_json,
        expert_profile=expert_profile, profile_bcq_json=profile_bcq_json,
        profile_alpha=profile_alpha, reserve_floor=reserve_floor,
    )


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f'expected {exc_type.__name__} from {fn.__name__}')


def test_parse_preonstar_v1_and_mtp():
    with tempfile.TemporaryDirectory() as td:
        n_L, E = 3, 8
        masses = [[float(e + L) for e in range(E)] for L in range(n_L)]
        p1 = _write_json(os.path.join(td, 'p1.json'),
                         _make_preonstar_v1(n_L, E, masses, include_mtp=True))
        res = P.load_expert_profile([p1], n_L, E)
        assert res['formats'] == ['p36-expert-profile-v1']
        assert res['models'] == ['qwen4-35b-a3b']
        assert res['mtp_skipped'] == 1
        assert res['total_routed_tokens'] == 300
        assert res['mass'].shape == (n_L, E)
        for L in range(n_L):
            for e in range(E):
                assert math.isclose(float(res['mass'][L, e]), masses[L][e])

        # hits-only fallback when mass sum is 0 for a layer
        zero_m = [[0.0] * E for _ in range(n_L)]
        hits = [[float(e + 1) for e in range(E)] for _ in range(n_L)]
        p_hits = _write_json(os.path.join(td, 'hits.json'),
                             _make_preonstar_v1(n_L, E, zero_m, layer_hits=hits))
        rh = P.load_expert_profile([p_hits], n_L, E)
        assert torch.allclose(rh['mass'], torch.tensor(hits, dtype=torch.float64))

        # multi-profile summing + comma-separated path parsing
        p2 = _write_json(os.path.join(td, 'p2.json'),
                         _make_preonstar_v1(n_L, E, masses))
        paths = P.parse_profile_paths([f'{p1},{p2}'])
        assert paths == [p1, p2]
        rsum = P.load_expert_profile(paths, n_L, E)
        assert torch.allclose(rsum['mass'], res['mass'] * 2.0)
        assert rsum['total_routed_tokens'] == 600


def test_parse_fallback_formats():
    with tempfile.TemporaryDirectory() as td:
        n_L, E = 2, 4
        # Format A: {"layers": {"0": [...], "1": [...]}}
        fa = _write_json(os.path.join(td, 'fa.json'), {'layers': {'0': [1, 2, 3, 4], '1': [4, 3, 2, 1]}})
        ra = P.load_expert_profile([fa], n_L, E)
        assert ra['formats'] == ['simple-dict']
        assert ra['mass'][0].tolist() == [1.0, 2.0, 3.0, 4.0]

        # Format B: {"layers": {"0": {"mass": [...], "hits": [...]}}}
        fb = _write_json(os.path.join(td, 'fb.json'), {
            'layers': {
                '0': {'mass': [0, 0, 5, 5], 'hits': [0, 0, 1, 2]},
                '1': {'mass': [2, 2, 0, 0], 'hits': [3, 4, 0, 0]},
            }
        })
        rb = P.load_expert_profile([fb], n_L, E)
        assert rb['mass'][0].tolist() == [0.0, 0.0, 5.0, 5.0]
        assert rb['hits'][1].tolist() == [3.0, 4.0, 0.0, 0.0]

        # Format C: top-level {"0": [...], "1": [...]}
        fc = _write_json(os.path.join(td, 'fc.json'), {'0': [1, 0, 1, 0], '1': [0, 1, 0, 1]})
        rc = P.load_expert_profile([fc], n_L, E)
        assert rc['mass'][1].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_reject_malformed_profiles():
    with tempfile.TemporaryDirectory() as td:
        n_L, E = 2, 4
        masses = [[1.0] * E for _ in range(n_L)]

        # disabled dump
        p_dis = _write_json(os.path.join(td, 'dis.json'),
                            _make_preonstar_v1(n_L, E, masses, enabled=False))
        _assert_raises(ValueError, P.load_expert_profile, [p_dis], n_L, E)

        # bad format version
        p_ver = _write_json(os.path.join(td, 'ver.json'),
                            _make_preonstar_v1(n_L, E, masses, fmt_version=2))
        _assert_raises(ValueError, P.load_expert_profile, [p_ver], n_L, E)

        # wrong n_layer
        p_nl = _write_json(os.path.join(td, 'nl.json'),
                           _make_preonstar_v1(n_L + 1, E, [[1.0] * E] * (n_L + 1)))
        _assert_raises(ValueError, P.load_expert_profile, [p_nl], n_L, E)

        # wrong n_expert
        p_ne = _write_json(os.path.join(td, 'ne.json'),
                           _make_preonstar_v1(n_L, E + 1, [[1.0] * (E + 1)] * n_L))
        _assert_raises(ValueError, P.load_expert_profile, [p_ne], n_L, E)

        # duplicate expert id
        dup = _make_preonstar_v1(n_L, E, masses)
        dup['layers'][0]['experts'][1]['id'] = 0
        p_dup = _write_json(os.path.join(td, 'dup.json'), dup)
        _assert_raises(ValueError, P.load_expert_profile, [p_dup], n_L, E)

        # negative mass
        neg = _make_preonstar_v1(n_L, E, masses)
        neg['layers'][0]['experts'][0]['mass'] = -0.5
        p_neg = _write_json(os.path.join(td, 'neg.json'), neg)
        _assert_raises(ValueError, P.load_expert_profile, [p_neg], n_L, E)

        # missing layer
        miss = _make_preonstar_v1(n_L, E, masses)
        miss['layers'].pop()
        p_miss = _write_json(os.path.join(td, 'miss.json'), miss)
        _assert_raises(ValueError, P.load_expert_profile, [p_miss], n_L, E)

        # non-finite mass (written directly as NaN token -> rejected)
        nan_path = os.path.join(td, 'nan.json')
        nan_doc = _make_preonstar_v1(n_L, E, masses)
        nan_doc['layers'][0]['experts'][0]['mass'] = float('nan')
        with open(nan_path, 'w') as f:
            json.dump(nan_doc, f)
        _assert_raises(ValueError, P.load_expert_profile, [nan_path], n_L, E)

        # invalid fallback shape
        bad_fb = _write_json(os.path.join(td, 'bad_fb.json'), {'layers': {'0': [1, 2], '1': [1, 2, 3, 4]}})
        _assert_raises(ValueError, P.load_expert_profile, [bad_fb], n_L, E)

        # invalid permutation in bcq.json
        bad_perm = _write_json(os.path.join(td, 'bad_bcq.json'), {
            'n_layers': 2,
            'layers': [
                {'layer': 0, 'expert_perm': [0, 0, 2, 3]},
                {'layer': 1, 'expert_perm': [0, 1, 2, 3]},
            ],
        })
        _assert_raises(ValueError, P.load_expert_perms, bad_perm, 2, 4)


def test_permutation_roundtrip_real_and_synthetic():
    # Synthetic round-trip
    n_L, E = 3, 12
    perms = [torch.randperm(E).tolist() for _ in range(n_L)]
    orig = torch.arange(n_L * E, dtype=torch.float64).reshape(n_L, E) + 1.0
    packed = torch.zeros_like(orig)
    for L in range(n_L):
        for packed_e, orig_e in enumerate(perms[L]):
            packed[L, packed_e] = orig[L, orig_e]
    unperm = P.unpermute_profile(packed, perms)
    assert torch.equal(unperm, orig), 'synthetic permutation round-trip mismatch'

    # Real bcq.json layout if present on host
    real_bcq = os.path.expanduser('~/bcq/v4a_cal4a_bcq.json')
    if os.path.exists(real_bcq):
        meta = json.load(open(real_bcq))
        rn_L = meta['n_layers']
        rE = len(meta['layers'][0]['expert_perm'])
        rperms = P.load_expert_perms(real_bcq, rn_L, rE)
        rorig = torch.arange(rn_L * rE, dtype=torch.float64).reshape(rn_L, rE) * 0.125 + 0.5
        rpacked = torch.zeros_like(rorig)
        for L in range(rn_L):
            perm_t = torch.tensor(rperms[L], dtype=torch.long)
            rpacked[L] = rorig[L, perm_t]
        runperm = P.unpermute_profile(rpacked, rperms)
        assert torch.equal(runperm, rorig), 'real v4a_cal4a_bcq.json round-trip mismatch'
        print(f'  real bcq.json round-trip OK ({rn_L} layers x {rE} experts)')


def test_reserve_floor_invariants():
    mg = torch.tensor([100.0, 50.0, 10.0, 1.0, 0.5], dtype=torch.float64)
    # session hammers only the coldest general expert
    ms = torch.tensor([0.0, 0.0, 0.0, 0.0, 500.0], dtype=torch.float64)

    # alpha=1.0 capped by reserve_floor=0.25 -> eff_alpha=0.75, general_weight=0.25
    blended, eff_a, applied = P.blend_routing_mass(mg, ms, profile_alpha=1.0, reserve_floor=0.25)
    assert applied is True
    assert math.isclose(eff_a, 0.75)
    assert math.isclose(float(blended.sum()), float(mg.sum()), rel_tol=1e-12)
    mg_norm = mg / mg.sum()
    b_norm = blended / blended.sum()
    # pointwise floor: every general expert keeps >= reserve_floor * gen_norm[e]
    assert torch.all(b_norm >= 0.25 * mg_norm - 1e-15)

    # alpha <= 1 - reserve_floor -> uncapped
    blended2, eff_a2, applied2 = P.blend_routing_mass(mg, ms, profile_alpha=0.4, reserve_floor=0.25)
    assert applied2 is True
    assert math.isclose(eff_a2, 0.4)
    assert math.isclose(float(blended2.sum()), float(mg.sum()), rel_tol=1e-12)
    assert torch.all((blended2 / blended2.sum()) >= 0.6 * mg_norm - 1e-15)

    # alpha=0 or reserve_floor=1 -> unchanged
    b0, ea0, ap0 = P.blend_routing_mass(mg, ms, profile_alpha=0.0, reserve_floor=0.25)
    assert not ap0 and ea0 == 0.0 and torch.equal(b0, mg)
    b1, ea1, ap1 = P.blend_routing_mass(mg, ms, profile_alpha=0.8, reserve_floor=1.0)
    assert not ap1 and ea1 == 0.0 and torch.equal(b1, mg)

    # zero session traffic -> unchanged
    bz, _, apz = P.blend_routing_mass(mg, torch.zeros_like(ms), profile_alpha=0.5, reserve_floor=0.25)
    assert not apz and torch.equal(bz, mg)

    # invalid bounds
    _assert_raises(ValueError, P.blend_routing_mass, mg, ms, profile_alpha=-0.1, reserve_floor=0.25)
    _assert_raises(ValueError, P.blend_routing_mass, mg, ms, profile_alpha=1.1, reserve_floor=0.25)
    _assert_raises(ValueError, P.blend_routing_mass, mg, ms, profile_alpha=0.5, reserve_floor=-0.01)
    _assert_raises(ValueError, P.blend_routing_mass, mg, ms, profile_alpha=0.5, reserve_floor=1.01)


def _load_head_bcq_quant():
    src = subprocess.check_output(['git', 'show', 'HEAD:code/bcq_quant.py'], cwd=REPO_ROOT, text=True)
    mod = types.ModuleType('bcq_quant_head')
    mod.__file__ = os.path.join(CODE_DIR, 'bcq_quant.py')
    exec(compile(src, 'HEAD:code/bcq_quant.py', 'exec'), mod.__dict__)
    return mod


def test_bit_identical_default_and_personalized_upgrade():
    n_L, E = 4, 16
    ladder = ['pv2', 'pv25', 'pv3', 'nf4b']
    ks = {'gate_up': 2048, 'down': 512}
    bpw = 2.836164

    with tempfile.TemporaryDirectory() as td:
        _make_synthetic_stats(td, n_layers=n_L, E=E)

        # 1. Bit-identical output vs HEAD when --expert-profile is omitted
        head_q = _load_head_bcq_quant()
        head_q.cmd_alloc(_alloc_args(td, name='head_base', bpw=bpw))
        Q.cmd_alloc(_alloc_args(td, name='new_base', bpw=bpw))
        head_bytes = open(os.path.join(td, 'head_base.json'), 'rb').read()
        new_bytes = open(os.path.join(td, 'new_base.json'), 'rb').read()
        assert head_bytes == new_bytes, 'default cmd_alloc output is not bit-identical to HEAD!'
        base_doc = json.loads(new_bytes)
        assert 'personalization' not in base_doc

        # 2. alpha=0 and reserve_floor=1.0 produce the exact same layers as baseline
        masses = [[1.0 if e == E - 1 else 0.0 for e in range(E)] for _ in range(n_L)]
        prof_path = _write_json(os.path.join(td, 'hot_cold_flip.json'),
                                _make_preonstar_v1(n_L, E, masses, include_mtp=True))
        Q.cmd_alloc(_alloc_args(td, name='a0', bpw=bpw, expert_profile=[prof_path],
                                profile_alpha=0.0, reserve_floor=0.25))
        a0_doc = json.load(open(os.path.join(td, 'a0.json')))
        assert a0_doc['layers'] == base_doc['layers']
        assert a0_doc['personalization']['shifted_items'] == 0
        assert a0_doc['personalization']['mtp_layers_skipped'] == 1

        Q.cmd_alloc(_alloc_args(td, name='rf1', bpw=bpw, expert_profile=[prof_path],
                                profile_alpha=0.9, reserve_floor=1.0))
        rf1_doc = json.load(open(os.path.join(td, 'rf1.json')))
        assert rf1_doc['layers'] == base_doc['layers']
        assert rf1_doc['personalization']['reserve_floor_capped'] is True
        assert rf1_doc['personalization']['general_weight'] == 1.0

        # 3. Session hammers cold HF experts (E-2, E-1) -> verify upgrade & exact byte budget
        hot_ids = (E - 2, E - 1)
        sess_orig = [[100.0 if e in hot_ids else 0.01 for e in range(E)] for _ in range(n_L)]
        prof_orig = _write_json(os.path.join(td, 'sess_orig.json'),
                                _make_preonstar_v1(n_L, E, sess_orig))
        Q.cmd_alloc(_alloc_args(td, name='pers_orig', bpw=bpw, expert_profile=[prof_orig],
                                profile_alpha=0.9, reserve_floor=0.25))
        po = json.load(open(os.path.join(td, 'pers_orig.json')))
        ps = po['personalization']
        assert ps['alpha'] == 0.9
        assert ps['reserve_floor'] == 0.25
        assert math.isclose(ps['effective_alpha'], 0.75)
        assert math.isclose(ps['general_weight'], 0.25)
        assert ps['reserve_floor_capped'] is True
        assert ps['unpermuted'] is False
        assert ps['upgraded_items'] > 0 and ps['downgraded_items'] > 0
        assert ps['shifted_items'] == ps['upgraded_items'] + ps['downgraded_items']

        # Hot session experts must be upgraded relative to baseline
        for L in range(n_L):
            for e in hot_ids:
                for proj in ('gate_up', 'down'):
                    t_base = ladder.index(base_doc['layers'][str(L)][proj][e])
                    t_pers = ladder.index(po['layers'][str(L)][proj][e])
                    assert t_pers > t_base, f'L{L} e{e} {proj}: expected upgrade, got {t_base} -> {t_pers}'

        # Exact byte-budget check against bpw * total_w
        total_bits = 0.0
        total_w = 0
        for L in range(n_L):
            for proj, nw in (('gate_up', 1024 * 2048), ('down', 2048 * 512)):
                for c in po['layers'][str(L)][proj]:
                    total_bits += C.bits_of(c, ks[proj], 'u8') * nw
                    total_w += nw
        budget_bits = bpw * total_w
        assert total_bits <= budget_bits + 1e-6, f'exceeded budget: {total_bits} > {budget_bits}'
        assert math.isclose(po['bpw_experts'], total_bits / total_w, rel_tol=1e-12)
        assert po['experts_bytes'] == int(total_bits / 8.0)

        # 4. Same session collected on a packed BCQ model (hot->cold permuted) + --profile-bcq-json
        #    MUST produce the exact same allocation as the unpermuted HF-ID profile!
        perms = []
        sess_packed = []
        for L in range(n_L):
            st_L = torch.load(os.path.join(td, 'stats', f'layer{L:02d}.pt'), map_location='cpu')
            perm = torch.argsort(st_L['mass'], descending=True, stable=True).tolist()
            perms.append(perm)
            sess_packed.append([sess_orig[L][orig_e] for orig_e in perm])
        bcq_json = _write_json(os.path.join(td, 'bcq.json'), {
            'n_layers': n_L,
            'layers': [{'layer': L, 'expert_perm': perms[L]} for L in range(n_L)],
        })
        prof_packed = _write_json(os.path.join(td, 'sess_packed.json'),
                                  _make_preonstar_v1(n_L, E, sess_packed))
        Q.cmd_alloc(_alloc_args(td, name='pers_unperm', bpw=bpw,
                                expert_profile=[prof_packed], profile_bcq_json=bcq_json,
                                profile_alpha=0.9, reserve_floor=0.25))
        pu = json.load(open(os.path.join(td, 'pers_unperm.json')))
        assert pu['layers'] == po['layers'], 'unpermuted packed profile did not match HF-ID profile!'
        assert pu['personalization']['unpermuted'] is True
        assert pu['personalization']['profile_bcq_json'] == bcq_json

        # 5. Composes with --casa and --mixquant-tail
        Q.cmd_alloc(_alloc_args(td, name='pers_casa_tail', bpw=bpw,
                                expert_profile=[prof_orig], profile_alpha=0.5, reserve_floor=0.25,
                                casa=True, mixquant_tail=True, min_layer_bpw=2.5,
                                max_low_frac=0.8, min_high_frac=0.01))
        pct = json.load(open(os.path.join(td, 'pers_casa_tail.json')))
        assert pct['sensitivity'] == 'casa'
        assert pct['safeguards']['enabled'] is True
        assert pct['bpw_experts'] <= bpw + 1e-9

        # 6. --profile-bcq-json without --expert-profile fails cleanly
        _assert_raises(SystemExit, Q.cmd_alloc, _alloc_args(td, name='bad', profile_bcq_json=bcq_json))


def main():
    tests = [
        test_parse_preonstar_v1_and_mtp,
        test_parse_fallback_formats,
        test_reject_malformed_profiles,
        test_permutation_roundtrip_real_and_synthetic,
        test_reserve_floor_invariants,
        test_bit_identical_default_and_personalized_upgrade,
    ]
    for fn in tests:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'personalize_alloc OK ({len(tests)}/{len(tests)})')


if __name__ == '__main__':
    main()
