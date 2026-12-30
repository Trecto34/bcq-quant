"""Preset defaults reach alloc/gptq, explicit flags win. python tests/presets/test_presets.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'code'))
import bcq_quant as q

def run(*argv):
    got = {}
    q.cmd_alloc = lambda a: got.update(vars(a)); q.cmd_gptq = lambda a: got.update(vars(a))
    sys.argv = ['bcq_quant.py', *argv]; q.main(); return got

for pre, args in (('bcq-v4', ()), ('bcq-m', ('--preset', 'bcq-m'))):
    a = run(*args, 'alloc'); assert (a['preset'], a['bpw'], a['ladder'], a['scales'], a['lam'], a['alpha'], a['name']) == (pre, 2.836164, 'pv2,pv25,pv3,nf4b', 'u8', 0.6, 0.7, 'alloc_' + pre.replace('-', '_')), a
a = run('--preset', 'bcq-s', 'alloc'); assert (a['bpw'], a['name'], a['scales']) == (2.67, 'alloc_bcq_s', 'u8'), a
a = run('--preset', 'bcq-s', 'alloc', '--bpw', '2.5'); assert a['bpw'] == 2.5, a
import bcq_spinor; bcq_spinor.make_quant_tensor = lambda orig, *_: orig   # no GPU here
g = run('gptq'); assert (g['alloc'], g['bs'], g['scales'], g['cb'], g['hchunk'], g['format'], g['flip_passes']) == ('alloc_bcq_v4', 2, 'u8', 'gauss', 32, 'v4', 2), g
g = run('--preset', 'bcq-m', 'gptq'); assert (g['alloc'], g['format']) == ('alloc_bcq_m', 'v3'), g
g = run('--preset', 'bcq-s', 'gptq', '--tag', 'x'); assert (g['alloc'], g['tag']) == ('alloc_bcq_s', 'x'), g
print('presets OK')
