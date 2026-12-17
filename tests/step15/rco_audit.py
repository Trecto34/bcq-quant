#!/usr/bin/env python3
"""Step 1.5 pre-screen: down_proj vs gate_up bit asymmetry, RCO allocations vs alloc_v4a_cal4a_u8.

Parses ISTA-DASLab RCO per-tensor allocation files (tensor-allocation/*.rco-allocation.txt) and our P3
allocation json, then compares, per layer, the expert-weight precision given to down_proj against
gate+up. Early exit when our allocation already gives down >= gate_up across deep layers and/or shows
no deficit vs the RCO files.

  python tests/step15/rco_audit.py --rco-dir artifacts/.../step-1.5 --alloc ~/bcq/work-cal4a/alloc_v4a_cal4a_u8.json \
      --out artifacts/.../step-1.5/rco_asymmetry_audit.json
"""
import argparse, json, os, re, statistics

# GGML storage types -> bits per weight. Block sizes measured from the installed llama.cpp headers
# (ggml-common.h): Q*_K and IQ*_* are 256-weight blocks, Q8_0 is 32. Q2_0 = 2 bits + f16 scale per 128.
GGML_BPW = {'BF16': 16.0, 'F32': 32.0, 'Q2_0': 2.125,
            'Q2_K': 84 / 32, 'Q3_K': 110 / 32, 'Q4_K': 144 / 32, 'Q5_K': 176 / 32, 'Q6_K': 210 / 32,
            'Q8_0': 34 / 4, 'IQ2_XXS': 66 / 32, 'IQ2_XS': 74 / 32, 'IQ2_S': 82 / 32,
            'IQ3_XXS': 98 / 32, 'IQ3_S': 110 / 32, 'IQ4_XS': 136 / 32, 'IQ1_S': 50 / 32}
# our BCQ codecs -> bits per weight
BCQ_BPW = {'q8r': 8.125, 'q6r': 6.125, 'nf4b': 4.125, 'pv3': 3.125, 'pv25': 2.625, 'pv2': 2.125}
DEEP = 20   # "deep layers" threshold

def parse_rco(path):
    """{tensor name: ggml type} from an rco-allocation.txt."""
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r'^(\S+):\s*(\S+)$', line)
        if m:
            out[m.group(1)] = m.group(2)
    return out

def rco_layer_bits(t):
    """Per layer: mean bits of ffn_down_exps vs ffn_gate_exps/ffn_up_exps."""
    rows = {}
    for L in range(40):
        dn = t.get(f'blk.{L}.ffn_down_exps.weight')
        ga = t.get(f'blk.{L}.ffn_gate_exps.weight')
        up = t.get(f'blk.{L}.ffn_up_exps.weight')
        if dn is None or ga is None:
            continue
        gu = [GGML_BPW[x] for x in (ga, up) if x is not None]
        rows[L] = dict(down=GGML_BPW[dn], gate_up=sum(gu) / len(gu),
                       down_type=dn, gate_type=ga, up_type=up)
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rco-dir', required=True)
    p.add_argument('--alloc', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--deep', type=int, default=DEEP)
    a = p.parse_args()
    alloc = json.load(open(a.alloc))
    layers = alloc['layers']
    ours = {}
    for L in range(len(layers)):
        e = layers[str(L)]
        ours[L] = dict(down=sum(BCQ_BPW[c] for c in e['down']) / len(e['down']),
                       gate_up=sum(BCQ_BPW[c] for c in e['gate_up']) / len(e['gate_up']))
    res = {'baseline_alloc': os.path.abspath(a.alloc),
           'ours': {'summary': alloc.get('summary'),
                    'bpw_experts': alloc.get('bpw_experts'),
                    'proj_kld': alloc.get('proj_kld'),
                    'per_layer': {str(L): dict(down=round(v['down'], 4), gate_up=round(v['gate_up'], 4),
                                              down_minus_gate_up=round(v['down'] - v['gate_up'], 4))
                                  for L, v in ours.items()}},
           'rco': {}}
    for f in sorted(os.listdir(a.rco_dir)):
        if not f.endswith('.rco-allocation.txt'):
            continue
        t = parse_rco(os.path.join(a.rco_dir, f))
        rows = rco_layer_bits(t)
        if not rows:
            continue
        deep = [v for L, v in rows.items() if L >= a.deep]
        name = f.replace('Qwen4-35B-A3B-GSQ-RCO-', '').replace('.rco-allocation.txt', '') if 'GSQ-RCO-' in f else f.replace('.rco-allocation.txt', '')
        res['rco'][name] = {
            'file': f,
            'tensors': len(t),
            'layers': len(rows),
            'per_layer': {str(L): dict(down=v['down'], gate_up=round(v['gate_up'], 4),
                                      down_minus_gate_up=round(v['down'] - v['gate_up'], 4),
                                      down_type=v['down_type'], gate_type=v['gate_type'])
                          for L, v in rows.items()},
            'deep_mean_down_minus_gate_up': round(statistics.mean(v['down'] - v['gate_up'] for v in deep), 4),
            'deep_layers_down_gt_gate_up': sum(v['down'] > v['gate_up'] for v in deep),
            'deep_layers': len(deep),
        }
    od = [v for L, v in ours.items() if L >= a.deep]
    oa = list(ours.values())
    res['ours_all'] = {'mean_down_minus_gate_up': round(statistics.mean(v['down'] - v['gate_up'] for v in oa), 4),
                       'layers_down_gt_gate_up': sum(v['down'] > v['gate_up'] for v in oa),
                       'layers': len(oa),
                       'mean_down_bpw': round(statistics.mean(v['down'] for v in oa), 4),
                       'mean_gate_up_bpw': round(statistics.mean(v['gate_up'] for v in oa), 4)}
    res['ours_deep'] = {'mean_down_minus_gate_up': round(statistics.mean(v['down'] - v['gate_up'] for v in od), 4),
                        'layers_down_gt_gate_up': sum(v['down'] > v['gate_up'] for v in od),
                        'layers': len(od)}
    # verdict: is down under-allocated in ours relative to the RCO reference imbalance?
    rco_gap = max((v['deep_mean_down_minus_gate_up'] for v in res['rco'].values()), default=0.0)
    ours_gap = res['ours_deep']['mean_down_minus_gate_up']
    res['verdict'] = {
        'ours_down_minus_gate_up_deep': ours_gap,
        'rco_max_down_minus_gate_up_deep': rco_gap,
        'ours_already_down_heavier': ours_gap > 0,
        'deficit_vs_rco': round(rco_gap - ours_gap, 4),
        'rco_consistent_down_heavier': all(v['deep_mean_down_minus_gate_up'] > 0 for v in res['rco'].values()),
        'early_exit': bool(ours_gap > 0),
        'rule': 'early-exit when our allocation already gives down_proj more bits than gate_up on deep '
                'layers, or when the RCO files show no consistent down_proj preference',
    }
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('ours_deep', 'verdict')}, indent=1))
    print('ours deep mean down-gate_up:', round(ours_gap, 4))
    for k, v in res['rco'].items():
        print(f'{k:10s} deep mean down-gate_up {v["deep_mean_down_minus_gate_up"]:+.4f} '
              f'({v["deep_layers_down_gt_gate_up"]}/{v["deep_layers"]} layers down>gate_up)')

if __name__ == '__main__':
    main()
