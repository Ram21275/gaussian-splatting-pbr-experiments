"""explore_size.py: POST-HOC, outside the protocol's decision. Ranking only. Adds one label-free size feature,
log tr(Sigma_merged) minus the snapshot's median log tr(Sigma) over splats, to the frozen fits."""
import json, numpy as np
from common import *
import fit as F
from scipy.stats import spearmanr

for s in SCENES:
    _, _, _, raw = read_dense(s); snaps = dict(S100=prune(raw))
    for st in ('S25', 'S12'): snaps[st] = dict(np.load(f'{D}/{s}/snap/{st}.npz'))
    for st in STAGES:
        S = snaps[st]; med = np.median(np.log((S['sc'].astype(np.float64) ** 2).sum(1)))
        for r in [r for r in F.data[s] if r['stage'] == st]:
            m = L.merged(S, r['i'], r['j']); size = float(np.log((m['sc'][0].astype(np.float64) ** 2).sum()) - med)
            r['feat'] = r['feat'][:16] + [size]; r['size'] = size
build0 = F.build; F.build = lambda kind, d=17: build0(kind, d)
out = {}
for s in SCENES:
    src = [x for x in SCENES if x != s]; train = F.data[src[0]] + F.data[src[1]]; rows = F.data[s]
    nz = F.col(train, 't'); eps_alt = 1e-3 * float(np.median(nz[nz > 0]))
    out[s] = {'size_alone': F.metrics(rows, F.col(rows, 'size'))[0]}
    for arm in F.ARMS:
        eps = eps_alt if arm.endswith('_eps') else 1e-8; lam, _ = F.select_lambda(arm, src, eps)
        out[s][arm] = F.metrics(rows, F.predict(F.fit(arm, train, lam, eps), rows))[0]
    print(s, {k: round(v, 3) for k, v in out[s].items()}, flush=True)
json.dump(out, open(f'{D}/explore_size.json', 'w'), indent=1)
