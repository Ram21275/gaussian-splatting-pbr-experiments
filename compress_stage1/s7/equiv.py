"""equiv.py: (1) batched probe terms == frozen scalar probe.terms on 300 random round-0 bicycle edges;
(2) on a small cropped bicycle snapshot, the optimized pipeline (contested edges + cap bin) selects exactly the same merges as the
reference that scores every edge, in every round (so conflicts that arise after the first changed choice are covered), for arms
C, B and Calpha, at the frozen bin width and at a 10x wider stress width."""
import sys, os, json, functools, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L, probe as PB, bprobe as BP, pipe
D = f'{L.AMP}/equiv'; os.makedirs(D, exist_ok=True); out = {}

S = L.load_round('bicycle', 0); rng = np.random.default_rng(5); e = rng.choice(len(S['w']), 300, replace=False)
E = np.asarray(S['edges'])[e].astype(np.int64); A = {k: np.asarray(S[k]) for k in L.KEYS}
tb = BP.score_edges(A, E)
ts = np.array([PB.terms(*pipe_sets) for pipe_sets in
               [(PB.tens(A, np.array([i, j])), {k: torch.as_tensor(np.asarray(v, np.float64).reshape(1, -1) if k != 'op' else np.asarray(v, np.float64).reshape(1), device='cuda')
                                                for k, v in L.merged(A, i, j).items()}) for i, j in E]])
out['batched_vs_scalar'] = dict(n=300, max_abs=float(np.abs(tb - ts).max()), max_rel=float((np.abs(tb - ts) / np.maximum(np.abs(ts), 1e-12)).max()))
print(out)

hdr, mu, op, sc, q, sh, app = L.read_ply(L.dense_ply('bicycle')); c = np.median(mu, 0)
from scipy.spatial import cKDTree
c0 = mu[np.argmin(np.linalg.norm(mu - c, axis=1))]; sel = np.sort(cKDTree(mu).query(c0, k=20000)[1])   # 20k splats nearest a populated centre
small = f'{D}/small.ply'; L.store_ply(small, hdr, mu[sel], np.clip(op[sel], 0, 1), sc[sel], q[sel], sh[sel], app)
out['small_splats'] = int(len(sel))
res = []
for h in (L.BIN_H, 10 * L.BIN_H):
    cb0 = L.cost_bins; L.cost_bins = functools.partial(cb0, h=h)
    for arm in ('C', 'B', 'Calpha'):
        a = pipe.run('bicycle', arm, f'{D}/{arm}_h{h}_opt', reference=False, src=small, ratio=0.1)
        r = pipe.run('bicycle', arm, f'{D}/{arm}_h{h}_ref', reference=True, src=small, ratio=0.1)
        pa = np.load(f'{D}/{arm}_h{h}_opt/pairs.npz'); pr = np.load(f'{D}/{arm}_h{h}_ref/pairs.npz')
        same = all(np.array_equal(pa[k], pr[k]) for k in pr.files) and pa.files == pr.files
        res.append(dict(h=h, arm=arm, rounds=len(pr.files), identical_pairs=bool(same), identical_ply=a['sha'] == r['sha'],
                        changed_frac_by_round=[x['changed_frac'] for x in a['rounds']], contested=[x['contested'] for x in a['rounds']],
                        accepted_extra=[x.get('accepted_extra_scored', 0) for x in a['rounds']], K=a['K']))
        print(res[-1], flush=True)
    L.cost_bins = cb0
out['pipeline'] = res; out['all_identical'] = all(x['identical_pairs'] and x['identical_ply'] for x in res)
json.dump(out, open(f'{D}/equiv.json', 'w'), indent=1); print('all identical:', out['all_identical'])
