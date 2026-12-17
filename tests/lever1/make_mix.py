"""Lever 1: cal4a (all 71 calib rows) + a domain/lang-stratified third of cal21 train rows -> new work dir corpus.pt.
Eval rows, domain list and ref_top64.pt stay cal4a's, so the corpus KLD and the domain-max P3 rule stay comparable.
  python tests/lever1/make_mix.py ~/bcq/work-cal4a ~/bcq/work-cal4a21 --n21 36"""
import argparse, collections, os, shutil, torch

ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--n21', type=int, default=36)
a = ap.parse_args()
c4 = torch.load(f'{a.src}/corpus.pt'); c21 = torch.load(f'{a.src}/cal21.pt'); m21 = c21['meta']
doms = list(c4['meta']['domains']); di = {d: i for i, d in enumerate(doms)}
train = list(range(m21['n_train']))  # rows[:n_train] are train; the val tail is never used
groups = collections.defaultdict(list)
for r in train: groups[(m21['domain'][r], m21['lang'][r])].append(r)
pick = []  # proportional per (domain, lang), largest remainder, first rows of each group (deterministic)
quota = {g: a.n21 * len(v) / len(train) for g, v in groups.items()}
base = {g: int(q) for g, q in quota.items()}
for g in sorted(quota, key=lambda g: -(quota[g] - base[g]))[: a.n21 - sum(base.values())]: base[g] += 1
for g, v in sorted(groups.items()): pick += v[: base[g]]
assert len(pick) == a.n21 and len(set(pick)) == a.n21
rows = c21['rows'][pick]; L = c4['calib'].shape[1]; assert rows.shape[1] == L
dom_ids = torch.tensor([di[m21['domain'][r]] for r in pick], dtype=c4['calib_dom'].dtype)  # same 6-domain token taxonomy as cal4a
out = dict(c4)
out['calib'] = torch.cat([c4['calib'], rows])
out['calib_dom'] = torch.cat([c4['calib_dom'], dom_ids[:, None].expand(-1, L)])
out['meta'] = dict(c4['meta']); out['meta']['calib'] = list(c4['meta']['calib']) + [f"cal21_{m21['domain'][r]}_{m21['lang'][r]}" for r in pick]
out['meta']['cal21_rows'] = pick
os.makedirs(a.dst, exist_ok=True)
torch.save(out, f'{a.dst}/corpus.pt')
for f in ('ref_top64.pt', 'sense.json', 'resident_base_hb995.json'): shutil.copy2(f'{a.src}/{f}', f'{a.dst}/{f}')
print('calib', tuple(out['calib'].shape), 'picked', collections.Counter((m21['domain'][r], m21['lang'][r]) for r in pick))
print('calib domains', collections.Counter(out['meta']['calib']))
