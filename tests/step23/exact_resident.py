"""Exact packed BC-250 resident bytes for a P3 allocation, using bcq_pack's own XCOAL packer on zero arrays.

experts = sum over layers of (all expert blobs, each 64B-aligned, + expert_table U32[E,8]) -- as bcq_pack.main.
Blob size depends only on codec, shape and scale mode, so one zero-array pack per (codec, proj, mode) is exact.
trunk and the bucketed lm_head come from a base json ({'budget_bytes': {'trunk': .., 'lm_head': ..}}).

  python tests/step23/exact_resident.py ALLOC.json [--scales u8] [--base resident_base_hb995.json]
  python tests/step23/exact_resident.py --check-container ~/bcq/v4a_cal4a_bcq.json   # self-check vs a real pack
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'code'))
from bcq_pack import pack_matrix_xcoal, PV  # noqa: E402

SHAPES = {'gate_up': (1024, 2048), 'down': (2048, 512)}  # [N, K] per expert (moe_intermediate 512, hidden 2048)
_cache = {}


def blob_bytes(codec, proj, scales):
    key = (codec, proj, scales)
    if key not in _cache:
        N, K = SHAPES[proj]
        codes = np.zeros((N, K // 2 if codec in PV else K), np.uint8)
        sc = np.ones((N, (K + 127) // 128), np.float16)
        _cache[key] = len(pack_matrix_xcoal(codes, sc, codec, scales)[0]) * 4
    return _cache[key]


def experts_bytes(layers, scales):
    """layers: {L: {'gate_up': [codec]*E, 'down': [codec]*E}} -> exact bytes incl. expert tables."""
    tot = 0
    for L in layers.values():
        E = len(L['gate_up'])
        tot += sum(blob_bytes(c, 'gate_up', scales) for c in L['gate_up'])
        tot += sum(blob_bytes(c, 'down', scales) for c in L['down'])
        tot += E * 8 * 4
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('alloc', nargs='?')
    ap.add_argument('--scales', default='u8', choices=('fp16', 'u8'))
    ap.add_argument('--base', default=os.path.expanduser('~/bcq/work-cal4a/resident_base_hb995.json'))
    ap.add_argument('--check-container')
    a = ap.parse_args()
    if a.check_container:  # a real pack: its per-layer codec lists must reproduce its recorded expert bytes
        j = json.load(open(a.check_container))
        layers = {str(m['layer']): {'gate_up': m['gate_up']['codecs'], 'down': m['down']['codecs']} for m in j['layers']}
        want = j['budget_bytes']['experts']
        got = {s: experts_bytes(layers, s) for s in ('fp16', 'u8')}
        print(json.dumps({'recorded_experts': want, 'computed': got,
                          'match': [s for s, v in got.items() if v == want]}))
        return
    al = json.load(open(a.alloc))
    base = json.load(open(a.base))['budget_bytes']
    ex = experts_bytes(al['layers'], a.scales)
    total = int(base['trunk']) + int(base['lm_head']) + ex
    print(json.dumps({'alloc': os.path.basename(a.alloc), 'scales': a.scales, 'counts': al.get('counts'),
                      'bpw_experts_alloc': al.get('bpw_experts'), 'experts_bytes_alloc_est': al.get('experts_bytes'),
                      'trunk': int(base['trunk']), 'lm_head_bucketed': int(base['lm_head']),
                      'experts': ex, 'total': total, 'total_gib': total / 2 ** 30,
                      'headroom_mib_to_12p5': (12.5 * 2 ** 30 - total) / 2 ** 20}, indent=1))


if __name__ == '__main__':
    main()
