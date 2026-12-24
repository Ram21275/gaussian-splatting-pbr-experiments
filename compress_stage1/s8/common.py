"""common.py: snapshots, symmetric pair features, scores (protocol.md)."""
import os, sys, math, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{H}/../s7'); sys.path.insert(0, H)
import mlib as L
SCENES = ('bicycle', 'garden', 'room'); STAGES = ('S100', 'S25', 'S12'); SEED = 20261224
D = f'{L.S1}/mrank'; KEYS = L.KEYS

def read_dense(scene):
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.dense_ply(scene))
    return hdr, app, int(mu.shape[0]), dict(mu=mu, sc=sc, q=q, op=op, sh=sh)

def prune(S):
    return dict(zip(KEYS, L.prune_by_opacity(*[S[k] for k in KEYS], L.NANOGS['opacity_threshold'])))

def graph(S):
    return L.knn_undirected_edges(L.knn_indices(S['mu'], k=L.NANOGS['k']))

def official_costs(S, E, n_mc=1):
    cp = L.CostParams(lam_geo=1.0, lam_sh=1.0); cp.n_mc = n_mc
    return L.edge_costs(E, *[S[k] for k in KEYS], cp)

def target_of(N0, frac): return int(round(frac * N0))

def loop(S, N0, K, score=None, log=lambda *a: None):
    """official NanoGS loop on a pruned snapshot down to K splats. score(S, E, w) -> ranking key (None = official cost w)."""
    p_cap = max(1, int(L.NANOGS['merge_cap'] * N0))
    while len(S['mu']) > K:
        N = len(S['mu']); E = graph(S); w = official_costs(S, E)
        key = w if score is None else score(S, E, w)
        pairs = L.greedy_pairs_from_edges(E, key, N=N, P=min(N - K, p_cap))
        assert len(pairs) > 0
        S = dict(zip(KEYS, L.merge_pairs(*[S[k] for k in KEYS], pairs))); assert len(S['mu']) == N - len(pairs)
        log(f'N {N} -> {len(S["mu"])}')
    return S

# ---------------------------------------------------------------- features
def _rot(q):
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12); w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)

class Pairs:
    """GPU copy of a snapshot; features(E, w) -> (n, 16) float32 and the analytic cost (n,)"""
    def __init__(self, S):
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device='cuda')
        self.S = {k: t(S[k]).float() for k in KEYS}
    @torch.no_grad()
    def features(self, E, w):
        a, b = E[:, 0].long(), E[:, 1].long(); S = self.S
        def one(i):
            s = S['sc'][i].double(); R = _rot(S['q'][i].double()); v = s * s + 1e-8
            Sig = (R * v[:, None, :]) @ R.transpose(1, 2); op = S['op'][i].double()
            vol = s.prod(1); mass = (2 * math.pi) ** 1.5 * op * vol + 1e-12
            lam = v.sort(1, descending=True).values
            thin = R.gather(2, s.argmin(1)[:, None, None].expand(-1, 3, 1))[:, :, 0]
            return dict(mu=S['mu'][i].double(), v=v, Sig=Sig, op=op, vol=vol.clamp_min(1e-30), mass=mass, lam=lam, thin=thin, sh=S['sh'][i])
        A, B = one(a), one(b); W = A['mass'] + B['mass']; pa = A['mass'] / W; pb = 1 - pa; d = A['mu'] - B['mu']
        I = torch.eye(3, device='cuda', dtype=torch.float64)
        Sm = pa[:, None, None] * A['Sig'] + pb[:, None, None] * B['Sig'] + (pa * pb)[:, None, None] * d[:, :, None] * d[:, None, :] + 1e-8 * I
        bound = (0.5 * (torch.logdet(Sm) - pa * A['v'].log().sum(1) - pb * B['v'].log().sum(1))).clamp_min(0)
        diff = A['sh'] - B['sh']; c_sh = (diff * diff).sum(1).double(); dc = (diff[:, :3] ** 2).sum(1).double(); hi = (diff[:, 3:] ** 2).sum(1).double()
        tr = 0.5 * (A['v'].sum(1) + B['v'].sum(1))
        maha = (d * torch.linalg.solve(0.5 * (A['Sig'] + B['Sig']), d)).sum(1).clamp_min(0)
        lo = lambda x, y: torch.minimum(x, y); up = lambda x, y: torch.maximum(x, y)
        r2a, r2b = (A['lam'][:, 1] / A['lam'][:, 0]).log(), (B['lam'][:, 1] / B['lam'][:, 0]).log()
        r3a, r3b = (A['lam'][:, 2] / A['lam'][:, 0]).log(), (B['lam'][:, 2] / B['lam'][:, 0]).log()
        geo = w.double() - c_sh
        F = torch.stack([torch.asinh(geo), torch.log1p(c_sh), torch.log1p(d.norm(dim=1) / tr.sqrt()), torch.log1p(maha),
                         torch.log(bound + 1e-8), torch.log(lo(A['vol'], B['vol']) / up(A['vol'], B['vol'])),
                         torch.log(lo(A['mass'], B['mass']) / up(A['mass'], B['mass'])), lo(A['op'], B['op']), up(A['op'], B['op']),
                         lo(r2a, r2b), up(r2a, r2b), lo(r3a, r3b), up(r3a, r3b), (A['thin'] * B['thin']).sum(1).abs(),
                         torch.log1p(dc), torch.log1p(hi)], 1)
        return F.float(), (bound + c_sh).float()

# ---------------------------------------------------------------- scorers
def build(kind, d=16):
    if kind == 'ridge': return torch.nn.Linear(d, 1)
    return torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.SiLU(), torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))

def scale(F, med, iqr): return ((F - med) / iqr).clamp(-10, 10)

def scorer(arm, scene, chunk=1_000_000):
    """score(S, E, w) for the rollout; arm in analytic | ridge | mlp. The fitted model for `scene` never saw `scene`."""
    if arm != 'analytic':
        ck = torch.load(f'{D}/models/{arm}_{scene}.pt', map_location='cuda', weights_only=True)
        m = build(arm.split('_')[0]).cuda(); m.load_state_dict(ck['state']); m.eval()
    @torch.no_grad()
    def score(S, E, w):
        P = Pairs(S); out = np.empty(len(E), np.float32)
        Et = torch.as_tensor(E, device='cuda'); wt = torch.as_tensor(w, device='cuda')
        for k in range(0, len(E), chunk):
            F, ana = P.features(Et[k:k + chunk], wt[k:k + chunk])
            s = ana if arm == 'analytic' else m(scale(F, ck['med'], ck['iqr']))[:, 0]
            out[k:k + chunk] = s.cpu().numpy()
        out[~np.isfinite(w)] = np.inf                       # edges the official greedy drops stay dropped
        return out
    return score
