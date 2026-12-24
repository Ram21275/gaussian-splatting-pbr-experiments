"""labels.py <scene> smoke|full : snapshots, edge sample, single-edit render labels (protocol.md)."""
import sys, os, json, time, numpy as np, torch
import torch.nn.functional as Fn
from common import *
from diag import Rend

def snapshots(scene):
    """yields (stage, snapshot, N0). S25 / S12 are the official NanoGS states; S25's PLY is checked against Stage 1's."""
    hdr, app, N0, raw = read_dense(scene); S = prune(raw); yield 'S100', S, N0
    for stage, frac in (('S25', 0.25), ('S12', 0.125)):
        d = f'{D}/{scene}/snap'; p = f'{d}/{stage}.npz'
        if os.path.exists(p): T = dict(np.load(p))
        else:
            T = loop(S, N0, target_of(N0, frac)); os.makedirs(d, exist_ok=True); np.savez(p, **T)
            if stage == 'S25':
                q = f'{d}/S25.ply'
                L.store_ply(q, hdr, T['mu'], np.clip(T['op'], 0, 1).astype(np.float32), T['sc'], T['q'], T['sh'], app)
                print('S25 identical to Stage 1 A_0.25:', L.sha(q) == L.sha(f'{L.S1}/runs/{scene}/A_0.25/point_cloud.ply'), flush=True); os.remove(q)
        yield stage, T, N0

def sample(E, w, N, N0, rng, n_quant, n_front):
    fin = np.nonzero(np.isfinite(w))[0]; srt = np.sort(w[fin]); F = np.searchsorted(srt, w[fin], side='left') / len(fin)
    K10 = target_of(N0, 0.1); pairs = L.greedy_pairs_from_edges(E, w, N=N, P=min(N - K10, int(0.5 * N0)))
    key = E[:, 0].astype(np.int64) * N + E[:, 1]; acc = np.searchsorted(key, pairs[:, 0].astype(np.int64) * N + pairs[:, 1])
    cstar = np.quantile(w[acc], 0.9); Fs = np.searchsorted(srt, cstar, side='left') / len(fin)
    chosen, kind, taken = [], [], set()
    def take(pool, n, tag):
        pool = fin[pool]; got = 0
        for e in rng.permutation(len(pool)):
            if got == n: break
            e = int(pool[e])
            if e not in taken: taken.add(e); chosen.append(e); kind.append(tag); got += 1
    for s in range(8): take((F >= s / 8) & (F < (s + 1) / 8), n_quant // 8, 'quantile')
    take((F >= 0.75 * Fs) & (F <= 1.25 * Fs), n_front, 'frontier')
    Fmap = np.full(len(w), np.nan); Fmap[fin] = F
    return np.array(chosen), kind, Fmap, float(Fs)

kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
def linear(I): return torch.where(I <= 0.04045, I / 12.92, ((I.clamp_min(0) + 0.055) / 1.055) ** 2.4)
def terms(D_):
    """(squared error, 0.25 * squared Sobel-gradient error) of a difference image (3,H,W), each / (3HW)"""
    k = torch.stack([kx, kx.T])[:, None].to(D_); g = Fn.conv2d(Fn.pad(D_[:, None], (1,) * 4, mode='replicate'), k)
    n = D_.numel(); return float((D_.double() ** 2).sum() / n), float(0.25 * (g.double() ** 2).sum() / n)

def cameras(R, order, pa, pb, n=8):
    out = []
    pts = torch.tensor(np.stack([pa, pb]), device='cuda', dtype=torch.float32); ph = torch.cat([pts, torch.ones(2, 1, device='cuda')], 1)
    for ci in order:
        c = R.cams[ci]; v = ph @ c.world_view_transform; x = ph @ c.full_proj_transform
        if bool((v[:, 2] > 0.2).all()) and bool((x[:, :2].abs() <= x[:, 3:]).all()): out.append(int(ci))
        if len(out) == n: break
    return out

def main(scene, mode):
    smoke = mode == 'smoke'; t0 = time.time()
    R = Rend(scene); order = np.random.default_rng(SEED).permutation(len(R.cams))
    dense = torch.load(f'{L.S1}/runs/{scene}/dense_train_renders.pt')
    assert [c.image_name for c in R.cams] == json.load(open(f'{L.S1}/runs/{scene}/split.json'))['train']
    rows, meta = [], {}; rng = np.random.default_rng(7 if smoke else SEED)
    for stage, S, N0 in snapshots(scene):
        E = graph(S); w = official_costs(S, E); N = len(S['mu'])
        n_q, n_f = (8, 3 if stage == 'S100' else 2) if smoke else (32, 32)
        if smoke: n_f = {'S100': 3, 'S25': 3, 'S12': 2}[stage]
        ids, kind, Fmap, Fs = sample(E, w, N, N0, rng, n_q, n_f)
        P = Pairs(S); Et = torch.as_tensor(E[ids], device='cuda'); wt = torch.as_tensor(w[ids], device='cuda')
        feat, ana = P.features(Et, wt); feat, ana = feat.cpu().numpy(), ana.cpu().numpy()
        kl256 = official_costs(S, E[ids], n_mc=256); del P
        R.load(S); base = {}; meta[stage] = dict(N=N, edges=len(E), F_star=Fs)
        for k, e in enumerate(ids):
            i, j = map(int, E[e]); m = L.merged(S, i, j); cams = cameras(R, order, S['mu'][i], S['mu'][j])
            for ci in cams:
                if ci not in base: base[ci] = R.render(ci)
            R.intervene(i, j, m); views = []
            for ci in cams:
                I, I0 = R.render(ci), base[ci]; mse, gr = terms(linear(I) - linear(I0))
                gt = R.cams[ci].original_image[:3].cuda().clamp(0, 1); G = dense[ci].cuda().float()
                views.append(dict(cam=ci, mse=mse, grad=gr, changed=int(((I - I0).abs().amax(0) > 0).sum()),
                                  d_photo=float(((I - gt) ** 2).mean() - ((I0 - gt) ** 2).mean()),
                                  d_dense=float(((I - G) ** 2).mean() - ((I0 - G) ** 2).mean())))
            R.restore()
            t = lambda v: float(np.mean([x['mse'] + x['grad'] for x in v])) if v else 0.0
            row = dict(stage=stage, edge_id=int(e), i=i, j=j, kind=kind[k], F=float(Fmap[e]), frontier=bool(0.75 * Fs <= Fmap[e] <= 1.25 * Fs),
                       official=float(w[e]), analytic=float(ana[k]), kl256=float(kl256[k]), feat=feat[k].tolist(),
                       t=t(views[:4]), t8=t(views), t_alt=t(views[4:]), n_cam=len(cams), views=views)
            if smoke:                                           # buffer edit against the explicit official merge_pairs scene
                row['check'] = None
                if cams and k % 4 == 0:
                    ci = cams[0]; R.intervene(i, j, m); I_buf = R.render(ci); R.restore(); back = R.render(ci)
                    keep = R.b, R.n, R.saved; R.load(L.apply_one(S, i, j)); I_exp = R.render(ci); R.b, R.n, R.saved = keep
                    row['check'] = dict(max_diff=float((I_exp - I_buf).abs().max()), restore_exact=bool(torch.equal(back, base[ci])))
            rows.append(row)
        print(scene, stage, meta[stage], f'{time.time() - t0:.0f}s', flush=True)
    os.makedirs(f'{D}/{scene}', exist_ok=True)
    json.dump(dict(scene=scene, mode=mode, meta=meta, rows=rows, sec=time.time() - t0), open(f'{D}/{scene}/{"smoke" if smoke else "labels"}.json', 'w'))
    t = np.array([r['t'] for r in rows])
    print(scene, mode, len(rows), 'edges; zero labels', int((t == 0).sum()), '; no camera', sum(r['n_cam'] == 0 for r in rows),
          '; t quantiles', np.quantile(t, [0, .1, .5, .9, 1]).tolist(), f'; {time.time() - t0:.0f}s')
    if smoke:
        c = [r['check'] for r in rows if r['check']]
        print('buffer vs explicit: max pixel diff', max(x['max_diff'] for x in c), '; restore exact', all(x['restore_exact'] for x in c), '; checked', len(c))

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
