"""groups.py <scene> : first-round group-score check against leaf-mixture KL and single-edit render error (protocol.md)."""
import sys, os, json, numpy as np, torch
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(1, f'{H}/../s8')
from fuse import *
from diag import Rend
from labels import terms, linear, cameras

def mixture_kl(G, ids, n=4096, seed=0):
    """MC estimate of W * KL(leaf mixture || moment-matched Gaussian), leaves = items of the first round"""
    gen = torch.Generator('cuda').manual_seed(seed); ix = torch.as_tensor(ids, device='cuda')
    W = G['W'][ix]; p = W / W.sum(); u = union(G, ix[None], full=True)
    full = lambda c: c[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
    Sig = full(G['C'][ix] / W[:, None]); Sm = full(u['C'] / u['W'][:, None])[0]; Lc = torch.linalg.cholesky(Sig)
    comp = torch.multinomial(p, n, replacement=True, generator=gen)
    x = G['m'][ix][comp] + (Lc[comp] @ torch.randn(n, 3, 1, device='cuda', dtype=torch.float64, generator=gen))[:, :, 0]
    def logn(mu, S):
        C = torch.linalg.cholesky(S); z = torch.linalg.solve_triangular(C, (x - mu).T, upper=False)
        return -0.5 * (z * z).sum(0) - C.diagonal().log().sum() - 1.5 * math.log(2 * math.pi)
    lp = torch.logsumexp(torch.stack([p[k].log() + logn(G['m'][ix][k], Sig[k]) for k in range(len(ids))]), 0)
    return float(W.sum() * (lp - logn(u['m'][0], Sm)).mean())

@torch.no_grad()
def main(scene):
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.dense_ply(scene))
    S = dict(zip(KEYS, L.prune_by_opacity(mu, sc, q, op, sh, L.NANOGS['opacity_threshold'])))
    lam = json.load(open(f'{D}/{scene}/lambda.json'))['lam']; G = leaf_stats(S); E = graph(S['mu'], 16); P = proposals(G, E, 'C', lam)
    rng = np.random.default_rng(SEED); picked = []
    for s in (2, 3, 4):
        idx, score = P[s]; ix = rng.choice(len(idx), 64, replace=False); ii = torch.as_tensor(ix, device='cuda')
        dg, _ = increments(G, idx[ii])
        picked += [dict(size=s, ids=i, score=float(v), dg=float(g)) for i, v, g in zip(idx[ii].cpu().numpy(), score[ii].cpu().numpy(), dg.cpu().numpy())]
    for r in picked: r['kl'] = mixture_kl(G, r['ids'])
    U = [union(G, torch.as_tensor(r['ids'][None].astype(np.int64), device='cuda'), full=True) for r in picked]
    merged = params({k: torch.cat([u[k] for u in U]) for k in G}); del G, P; torch.cuda.empty_cache()
    R = Rend(scene); order = np.random.default_rng(SEED).permutation(len(R.cams)); R.load(S); base = {}
    for n, r in enumerate(picked):
        ids = r['ids']; m = {k: merged[k][n:n + 1] for k in KEYS}; cams = cameras(R, order, S['mu'][ids[0]], S['mu'][ids[1]], 4)
        for ci in cams:
            if ci not in base: base[ci] = R.render(ci)
        R.intervene(ids[0], ids[1], m)                                      # zeroes the first two, adds the replacement
        if len(ids) > 2: R.b['op'][torch.as_tensor(ids[2:].astype(np.int64), device='cuda')] = 0
        v = [sum(terms(linear(R.render(ci)) - linear(base[ci]))) for ci in cams]; R.restore()
        r['render'] = float(np.mean(v)) if v else 0.0
    out = {}
    for name, sel in (('size2', [r for r in picked if r['size'] == 2]), ('size3', [r for r in picked if r['size'] == 3]),
                      ('size4', [r for r in picked if r['size'] == 4]), ('all', picked)):
        per = lambda k: [r[k] / (r['size'] - 1) for r in sel]; sc_ = [r['score'] for r in sel]
        out[name] = dict(n=len(sel), spearman_score_vs_kl=float(spearmanr(sc_, per('kl')).statistic),
                         spearman_score_vs_render=float(spearmanr(sc_, per('render')).statistic),
                         bound_holds=float(np.mean([r['kl'] <= r['dg'] * 1.05 + 1e-12 for r in sel])),
                         median_score=float(np.median(sc_)), median_render_per_removed=float(np.median(per('render'))))
    json.dump(out, open(f'{D}/{scene}/groups.json', 'w'), indent=1); print(scene, json.dumps(out))

if __name__ == '__main__': main(sys.argv[1])
