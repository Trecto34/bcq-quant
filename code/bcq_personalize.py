"""Personalized expert-allocation helpers consuming PreonStar --expert-profile JSON.

Supports:
  1. Official PreonStar format v1 ("format": "p36-expert-profile", "format_version": 1),
     as emitted by `--expert-profile FILE`, `P36_EXPERT_PROFILE=FILE`, or `GET /expert-profile`.
     Optional MTP draft head rows (role == "mtp_draft_head") are skipped cleanly.
  2. Simple fallback dict/list formats for synthetic or offline scripts:
       - {"layers": {"0": [m0, ...], ...}}
       - {"layers": {"0": {"mass": [...], "hits": [...]}, ...}}
       - {"layers": [{"layer": 0, "mass": [...], "hits": [...]}, ...]}
       - {"0": [m0, ...], ...}

When a profile was collected on a packed BCQ model (where `code/bcq_pack.py` permuted
experts hot->cold and recorded `layers[L]["expert_perm"]` in `bcq.json`), PreonStar logs
packed expert indices (`packed_e`). Pass `--profile-bcq-json bcq.json` to invert each
layer's permutation back to source HF expert IDs: `orig_arr[perm[packed_e]] = packed_arr[packed_e]`.

Blending & Reserve Floor:
  Given per-layer general mass `mass_gen` and session mass `mass_sess`:
    effective_alpha = min(profile_alpha, 1.0 - reserve_floor)
    general_weight  = 1.0 - effective_alpha          # guaranteed >= reserve_floor
    blended_norm    = general_weight * norm(mass_gen) + effective_alpha * norm(mass_sess)
    mass_out        = blended_norm * sum(mass_gen)   # preserves layer mass scale

Because `blended_norm[e] >= reserve_floor * norm(mass_gen)[e]` for every expert `e`,
no domain or general-purpose expert can collapse to zero even at `profile_alpha=1.0`.
"""
import json
import math
import torch

PREONSTAR_FORMAT = 'p36-expert-profile'
PREONSTAR_VERSION = 1


def parse_profile_paths(raw_args):
    """Flatten repeatable and/or comma-separated --expert-profile CLI arguments."""
    if not raw_args:
        return []
    if isinstance(raw_args, str):
        raw_args = [raw_args]
    paths = []
    for item in raw_args:
        for part in str(item).split(','):
            p = part.strip()
            if p:
                paths.append(p)
    return paths


def _validate_nonneg_finite(val, ctx):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f'{ctx}: expected numeric value, got {val!r}')
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f'{ctx}: expected finite non-negative number, got {val!r}')
    return f


def _parse_preonstar_v1(doc, n_layers, n_experts, path):
    if doc.get('format_version') != PREONSTAR_VERSION:
        raise ValueError(
            f'{path}: unsupported {PREONSTAR_FORMAT} format_version {doc.get("format_version")!r} '
            f'(expected {PREONSTAR_VERSION})'
        )
    if doc.get('enabled') is not True:
        raise ValueError(
            f'{path}: expert profile has enabled={doc.get("enabled")!r}; refusing to allocate from disabled dump'
        )
    if doc.get('n_layer') != n_layers:
        raise ValueError(
            f'{path}: n_layer mismatch (profile has {doc.get("n_layer")!r}, stats have {n_layers})'
        )
    if doc.get('n_expert') != n_experts:
        raise ValueError(
            f'{path}: n_expert mismatch (profile has {doc.get("n_expert")!r}, stats have {n_experts})'
        )
    raw_layers = doc.get('layers')
    if not isinstance(raw_layers, list):
        raise ValueError(f'{path}: expected "layers" to be a list')

    mass = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    hits = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    seen_layers = set()
    mtp_skipped = 0
    total_tokens = 0

    for entry in raw_layers:
        if not isinstance(entry, dict):
            raise ValueError(f'{path}: each entry in "layers" must be an object')
        if entry.get('role') == 'mtp_draft_head':
            mtp_skipped += 1
            continue
        L = entry.get('layer')
        if isinstance(L, bool) or not isinstance(L, int) or not (0 <= L < n_layers):
            raise ValueError(f'{path}: invalid layer index {L!r} (expected 0..{n_layers - 1})')
        if L in seen_layers:
            raise ValueError(f'{path}: duplicate layer index {L}')
        seen_layers.add(L)

        rt = entry.get('routed_tokens', 0)
        if not isinstance(rt, bool) and isinstance(rt, (int, float)) and rt >= 0:
            total_tokens += int(rt)

        experts = entry.get('experts')
        if not isinstance(experts, list):
            raise ValueError(f'{path}: layer {L} missing "experts" list')
        seen_exp = set()
        for ex in experts:
            if not isinstance(ex, dict):
                raise ValueError(f'{path}: layer {L} has non-object expert entry')
            eid = ex.get('id')
            if isinstance(eid, bool) or not isinstance(eid, int) or not (0 <= eid < n_experts):
                raise ValueError(f'{path}: layer {L} invalid expert id {eid!r} (expected 0..{n_experts - 1})')
            if eid in seen_exp:
                raise ValueError(f'{path}: layer {L} duplicate expert id {eid}')
            seen_exp.add(eid)
            h = _validate_nonneg_finite(ex.get('hits', 0.0), f'{path}: layer {L} expert {eid} hits')
            m = _validate_nonneg_finite(ex.get('mass', 0.0), f'{path}: layer {L} expert {eid} mass')
            hits[L, eid] = h
            mass[L, eid] = m
        if len(seen_exp) != n_experts:
            raise ValueError(f'{path}: layer {L} has {len(seen_exp)} experts, expected {n_experts}')
        if float(mass[L].sum()) == 0.0 and float(hits[L].sum()) > 0.0:
            mass[L] = hits[L].clone()

    if len(seen_layers) != n_layers:
        missing = sorted(set(range(n_layers)) - seen_layers)
        raise ValueError(f'{path}: missing layers {missing}')

    if 'total_routed_tokens' in doc and not isinstance(doc['total_routed_tokens'], bool):
        if isinstance(doc['total_routed_tokens'], (int, float)) and doc['total_routed_tokens'] >= 0:
            total_tokens = int(doc['total_routed_tokens'])

    return {
        'mass': mass,
        'hits': hits,
        'format': f'{PREONSTAR_FORMAT}-v{PREONSTAR_VERSION}',
        'model': doc.get('model'),
        'total_routed_tokens': total_tokens,
        'mtp_skipped': mtp_skipped,
    }


def _parse_vector_entry(entry, n_experts, ctx):
    if isinstance(entry, list):
        if len(entry) != n_experts:
            raise ValueError(f'{ctx}: expected {n_experts} entries, got {len(entry)}')
        vals = [_validate_nonneg_finite(v, f'{ctx}[{i}]') for i, v in enumerate(entry)]
        t = torch.tensor(vals, dtype=torch.float64)
        return t, t.clone()
    if isinstance(entry, dict):
        if 'mass' not in entry and 'hits' not in entry:
            raise ValueError(f'{ctx}: dict entry must contain "mass" and/or "hits"')
        raw_h = entry.get('hits')
        raw_m = entry.get('mass')
        h = None
        m = None
        if raw_h is not None:
            if not isinstance(raw_h, list) or len(raw_h) != n_experts:
                raise ValueError(f'{ctx}.hits: expected list of length {n_experts}')
            h = torch.tensor([_validate_nonneg_finite(v, f'{ctx}.hits[{i}]') for i, v in enumerate(raw_h)],
                             dtype=torch.float64)
        if raw_m is not None:
            if not isinstance(raw_m, list) or len(raw_m) != n_experts:
                raise ValueError(f'{ctx}.mass: expected list of length {n_experts}')
            m = torch.tensor([_validate_nonneg_finite(v, f'{ctx}.mass[{i}]') for i, v in enumerate(raw_m)],
                             dtype=torch.float64)
        if m is None:
            m = h.clone()
        elif h is None:
            h = torch.zeros(n_experts, dtype=torch.float64)
        elif float(m.sum()) == 0.0 and float(h.sum()) > 0.0:
            m = h.clone()
        return m, h
    raise ValueError(f'{ctx}: expected list or dict, got {type(entry).__name__}')


def _parse_simple_fallback(doc, n_layers, n_experts, path):
    mass = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    hits = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    seen = set()

    if isinstance(doc.get('layers'), list):
        for entry in doc['layers']:
            if not isinstance(entry, dict):
                raise ValueError(f'{path}: fallback "layers" list entries must be objects')
            if entry.get('role') == 'mtp_draft_head':
                continue
            L = entry.get('layer')
            if isinstance(L, bool) or not isinstance(L, int) or not (0 <= L < n_layers):
                raise ValueError(f'{path}: invalid layer index {L!r} (expected 0..{n_layers - 1})')
            if L in seen:
                raise ValueError(f'{path}: duplicate layer index {L}')
            seen.add(L)
            mass[L], hits[L] = _parse_vector_entry(entry, n_experts, f'{path}: layer {L}')
    else:
        layer_map = doc['layers'] if isinstance(doc.get('layers'), dict) else doc
        if not isinstance(layer_map, dict) or not layer_map:
            raise ValueError(f'{path}: unrecognized expert profile format')
        for k, entry in layer_map.items():
            try:
                L = int(k)
            except (TypeError, ValueError):
                raise ValueError(f'{path}: unrecognized layer key {k!r}')
            if not (0 <= L < n_layers):
                raise ValueError(f'{path}: layer key {L} out of range 0..{n_layers - 1}')
            if L in seen:
                raise ValueError(f'{path}: duplicate layer key {L}')
            seen.add(L)
            mass[L], hits[L] = _parse_vector_entry(entry, n_experts, f'{path}: layer {L}')

    if len(seen) != n_layers:
        missing = sorted(set(range(n_layers)) - seen)
        raise ValueError(f'{path}: missing layers {missing}')

    return {
        'mass': mass,
        'hits': hits,
        'format': 'simple-dict',
        'model': doc.get('model'),
        'total_routed_tokens': int(doc.get('total_routed_tokens', 0))
        if not isinstance(doc.get('total_routed_tokens', 0), bool)
        and isinstance(doc.get('total_routed_tokens', 0), (int, float))
        else 0,
        'mtp_skipped': 0,
    }


def load_expert_profile(paths, n_layers, n_experts):
    """Load and sum one or more expert profile JSON files into [n_layers, n_experts] float64 tensors."""
    if isinstance(paths, str):
        paths = parse_profile_paths([paths])
    if not paths:
        raise ValueError('no expert profile paths supplied')

    total_mass = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    total_hits = torch.zeros(n_layers, n_experts, dtype=torch.float64)
    formats = []
    models = []
    total_tokens = 0
    mtp_skipped = 0

    for path in paths:
        with open(path, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        if not isinstance(doc, dict):
            raise ValueError(f'{path}: top-level JSON must be an object')
        if doc.get('format') == PREONSTAR_FORMAT:
            parsed = _parse_preonstar_v1(doc, n_layers, n_experts, path)
        else:
            parsed = _parse_simple_fallback(doc, n_layers, n_experts, path)
        total_mass += parsed['mass']
        total_hits += parsed['hits']
        formats.append(parsed['format'])
        if parsed['model'] is not None:
            models.append(parsed['model'])
        total_tokens += parsed['total_routed_tokens']
        mtp_skipped += parsed['mtp_skipped']

    return {
        'mass': total_mass,
        'hits': total_hits,
        'paths': list(paths),
        'formats': formats,
        'models': models,
        'total_routed_tokens': total_tokens,
        'mtp_skipped': mtp_skipped,
    }


def load_expert_perms(bcq_json_path, n_layers, n_experts):
    """Load and validate per-layer hot->cold `expert_perm` mappings from a packed `bcq.json`.

    In `code/bcq_pack.py`, `perm[packed_e] == orig_hf_e`.
    """
    with open(bcq_json_path, 'r', encoding='utf-8') as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or not isinstance(doc.get('layers'), list):
        raise ValueError(f'{bcq_json_path}: expected object with "layers" list')
    if 'n_layers' in doc and doc['n_layers'] != n_layers:
        raise ValueError(f'{bcq_json_path}: n_layers mismatch ({doc["n_layers"]!r} != {n_layers})')

    perms = [None] * n_layers
    expected_ids = list(range(n_experts))
    for entry in doc['layers']:
        if not isinstance(entry, dict):
            raise ValueError(f'{bcq_json_path}: each layer entry must be an object')
        L = entry.get('layer')
        if isinstance(L, bool) or not isinstance(L, int) or not (0 <= L < n_layers):
            raise ValueError(f'{bcq_json_path}: invalid layer index {L!r} (expected 0..{n_layers - 1})')
        if perms[L] is not None:
            raise ValueError(f'{bcq_json_path}: duplicate layer index {L}')
        perm = entry.get('expert_perm')
        if not isinstance(perm, list) or len(perm) != n_experts:
            raise ValueError(f'{bcq_json_path}: layer {L} expert_perm must have length {n_experts}')
        if any(isinstance(x, bool) or not isinstance(x, int) for x in perm):
            raise ValueError(f'{bcq_json_path}: layer {L} expert_perm must contain integers')
        if sorted(perm) != expected_ids:
            raise ValueError(f'{bcq_json_path}: layer {L} expert_perm is not a valid permutation of 0..{n_experts - 1}')
        perms[L] = perm

    missing = [L for L, p in enumerate(perms) if p is None]
    if missing:
        raise ValueError(f'{bcq_json_path}: missing expert_perm for layers {missing}')
    return perms


def unpermute_profile(values, perms):
    """Invert packed BCQ expert indices back to source HF expert IDs.

    `perms[L][packed_e] = orig_hf_e`, so `out[L, perms[L][packed_e]] = values[L, packed_e]`.
    """
    n_layers, n_experts = values.shape
    if len(perms) != n_layers:
        raise ValueError(f'perms length {len(perms)} != n_layers {n_layers}')
    out = torch.zeros_like(values)
    for L in range(n_layers):
        perm = perms[L]
        if len(perm) != n_experts:
            raise ValueError(f'layer {L}: perm length {len(perm)} != n_experts {n_experts}')
        idx = torch.tensor(perm, dtype=torch.long)
        out[L].scatter_(0, idx, values[L])
    return out


def validate_blend_params(profile_alpha, reserve_floor):
    if not (0.0 <= profile_alpha <= 1.0) or not math.isfinite(profile_alpha):
        raise ValueError(f'--profile-alpha must be in [0, 1], got {profile_alpha!r}')
    if not (0.0 <= reserve_floor <= 1.0) or not math.isfinite(reserve_floor):
        raise ValueError(f'--reserve-floor must be in [0, 1], got {reserve_floor!r}')
    return min(float(profile_alpha), 1.0 - float(reserve_floor))


def blend_routing_mass(mass_gen, mass_sess, profile_alpha=0.5, reserve_floor=0.25):
    """Blend normalized general and session routing mass for one layer with a reserve floor.

    Returns (blended_mass, effective_alpha, applied_bool).
    Guarantees general-domain weight (1 - effective_alpha) >= reserve_floor and preserves
    total layer mass sum(mass_gen).
    """
    eff_alpha = validate_blend_params(profile_alpha, reserve_floor)
    mg = mass_gen.double()
    ms = mass_sess.double()
    gen_sum = float(mg.sum())
    sess_sum = float(ms.sum())
    if eff_alpha == 0.0 or gen_sum <= 0.0 or sess_sum <= 0.0:
        return mg.clone(), eff_alpha, False
    gen_norm = mg / gen_sum
    sess_norm = ms / sess_sum
    blended = ((1.0 - eff_alpha) * gen_norm + eff_alpha * sess_norm) * gen_sum
    return blended, eff_alpha, True


def summarize_alloc_shifts(items, ladder, base_tier, pers_tier, sess_mass):
    """Compute summary statistics comparing baseline and personalized tier assignments."""
    upgraded = 0
    downgraded = 0
    max_delta = 0
    by_proj = {
        'gate_up': {'upgraded': 0, 'downgraded': 0, 'shifted': 0, 'total': 0},
        'down': {'upgraded': 0, 'downgraded': 0, 'shifted': 0, 'total': 0},
    }
    top_up = []
    for k, (L, e, proj, _, _) in enumerate(items):
        d = int(pers_tier[k]) - int(base_tier[k])
        bp = by_proj[proj]
        bp['total'] += 1
        if d > 0:
            upgraded += 1
            bp['upgraded'] += 1
            bp['shifted'] += 1
            top_up.append((d, float(sess_mass[L, e]), L, e, proj, ladder[base_tier[k]], ladder[pers_tier[k]]))
        elif d < 0:
            downgraded += 1
            bp['downgraded'] += 1
            bp['shifted'] += 1
        if abs(d) > max_delta:
            max_delta = abs(d)
    top_up.sort(key=lambda x: (-x[0], -x[1], x[2], x[3], x[4]))
    total = len(items)
    shifted = upgraded + downgraded
    return {
        'shifted_items': shifted,
        'upgraded_items': upgraded,
        'downgraded_items': downgraded,
        'total_items': total,
        'shifted_frac': (shifted / total) if total else 0.0,
        'shifted_by_proj': by_proj,
        'max_tier_delta': max_delta,
        'top_upgraded': [
            {
                'layer': L,
                'expert': e,
                'proj': proj,
                'from': c_from,
                'to': c_to,
                'tier_delta': d,
                'session_mass': round(sm, 6),
            }
            for d, sm, L, e, proj, c_from, c_to in top_up[:10]
        ],
    }
