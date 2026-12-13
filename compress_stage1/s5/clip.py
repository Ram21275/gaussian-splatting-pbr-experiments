"""clip.py <scene>: choose clipped per-channel 4-bit ranges from training-view renders only. Per-channel quantile range, clip
fraction p shared within each SH band (0, 1, 2, 3), p in CLIP_GRID; coordinate descent over bands from min/max (p = 0),
2 sweeps, criterion = training data term of the nearest-rounded 4-bit coefficients; ties keep the smaller p.
-> q4/<scene>/clip.json (chosen p per band, lo/hi, search trace, time)"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from q4lib import *
scene = sys.argv[1]; os.makedirs(f'{Q4}/{scene}', exist_ok=True)
raw0, rawS = load(scene); A = rawS[:, 11:]; tr = Trainer(scene, raw0); t0 = time.time()
cache = {}
def J(pb):
    k = tuple(pb)
    if k not in cache:
        lo, hi = clip_grid(A, pb); cache[k] = tr.data_term(deq(nearest(A, lo, hi), lo, hi))
    return cache[k]
p = [0.0] * 4; trace = [dict(p=list(p), data=J(p))]; print(scene, 'minmax', trace[0]['data'], flush=True)
for sweep in range(2):
    for b in range(4):
        best = (J(p), p[b])
        for v in CLIP_GRID:
            q = list(p); q[b] = v; j = J(q)
            if j < best[0] - 1e-12 or (j == best[0] and v < best[1]): best = (j, v)
        p[b] = best[1]; trace.append(dict(sweep=sweep, band=b, p=list(p), data=best[0])); print(scene, 'sweep', sweep, 'band', b, p, best[0], flush=True)
lo, hi = clip_grid(A, p); mlo, mhi = minmax_grid(A); qn = nearest(A, lo, hi)
res = dict(scene=scene, p_band=p, lo=lo.tolist(), hi=hi.tolist(), data_minmax=trace[0]['data'], data_clipped=J(p),
           data_fp=tr.data_term(A), range_ratio_band=[float(np.mean(((hi - lo) / (mhi - mlo))[BAND == b])) for b in range(4)],
           frac_clipped_values=float(((A < lo) | (A > hi)).mean()), n_evals=len(cache), trace=trace, select_s=time.time() - t0)
json.dump(res, open(f'{Q4}/{scene}/clip.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ('lo', 'hi', 'trace')}, indent=1))
