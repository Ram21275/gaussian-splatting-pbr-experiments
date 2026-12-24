"""posthoc.py : descriptive breakdown written AFTER the results; not part of any decision rule."""
import sys, json, numpy as np
H = __file__.rsplit('/', 1)[0]; sys.path.insert(0, H)
from invsplit import *
out = {}
for s in SCENES:
    rows = json.load(open(f'{D}/{s}/full.json'))['rows']; _, _, op, sc, q, _, _ = L.read_ply(L.official_ply(s))
    i = np.array([r['splat'] for r in rows]); P = np.array([r['E_parent'] for r in rows]); O = np.array([min(r['E_bank']) for r in rows])
    f = lambda m: None if not m.any() else dict(n=int(m.sum()), oracle_over_parent=float(O[m].sum() / P[m].sum()), oracle_better_frac=float((O[m] < P[m]).mean()))
    sat = op[i] >= 1 - 2e-6; size = np.array([r['size_quartile'] for r in rows]); top = np.argsort(-O + 0 * P)[:5]
    out[s] = dict(oracle_or_keep_over_parent=float(np.minimum(O, P).sum() / P.sum()), median_oracle_over_parent=float(np.median(O / np.maximum(P, 1e-30))),
                  saturated_parent=f(sat), unsaturated_parent=f(~sat), by_size_quartile={int(k): f(size == k) for k in range(4)},
                  top5_parents_share_of_sum_oracle=float(np.sort(O)[-5:].sum() / O.sum()))
    print(s, json.dumps(out[s]))
json.dump(out, open(f'{H}/results/posthoc.json', 'w'), indent=1)
