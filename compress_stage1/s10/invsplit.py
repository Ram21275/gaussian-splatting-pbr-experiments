"""invsplit.py: the inverse split, the candidate bank, PLY round trip, and the selectors (protocol.md)."""
import os, sys, math, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{H}/../s7')
import mlib as L
from nanogs.utils.splat_utils import rotmat_to_quat_batch, quat_to_rotmat_batch
from nanogs.utils.merge import moment_matching
SEED, R_SPLIT, KEYS = 20261224, 0.65, L.KEYS
D = f'{L.S1}/invsplit'; SCENES = ('bicycle', 'garden', 'room')

def bank():
    """16 unoriented axes in the principal frame: e1 e2 e3 + 13 seeded farthest-point directions"""
    rng = np.random.default_rng(SEED); c = rng.standard_normal((20000, 3)); c /= np.linalg.norm(c, axis=1, keepdims=True)
    B = list(np.eye(3))
    for _ in range(13): B.append(c[np.argmin(np.abs(c @ np.array(B).T).max(1))])
    return np.array(B)

def frame(sc, q):
    """principal frame (n,3,3) columns and descending scales (n,3), deterministic for near-equal scales"""
    q = q.astype(np.float64); q = q / np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                  2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    order = np.argsort(-sc, axis=1, kind='stable'); s = np.take_along_axis(sc, order, 1).astype(np.float64)
    R = np.take_along_axis(R, order[:, None, :], 2)
    big = np.take_along_axis(R, np.abs(R).argmax(1)[:, None, :], 1); R = R * np.where(big < 0, -1.0, 1.0)
    R[:, :, 2] = np.cross(R[:, :, 0], R[:, :, 1])
    return R, s

def split(P, v):
    """P: dict of n parents (activated); v: (n,3) unit axes in each principal frame -> (plus, minus) dicts, float32"""
    R, s = frame(P['sc'], P['q']); n = len(v)
    Sig = (R * (s * s)[:, None, :]) @ R.transpose(0, 2, 1)
    d = R_SPLIT * np.einsum('nij,nj->ni', R, s * v)
    ev, V = np.linalg.eigh(Sig - d[:, :, None] * d[:, None, :]); ev = ev[:, ::-1]; V = V[:, :, ::-1].copy()
    V[np.linalg.det(V) < 0, :, 2] *= -1
    a = P['op'].astype(np.float64); ac = a / (1 + np.sqrt(np.clip(1 - a, 0, 1)))
    child = lambda sign: dict(mu=(P['mu'].astype(np.float64) + sign * d).astype(np.float32), sc=np.sqrt(np.maximum(ev, 1e-18)).astype(np.float32),
                              q=rotmat_to_quat_batch(V.astype(np.float32)), op=ac.astype(np.float32), sh=P['sh'].copy())
    return child(1), child(-1), dict(min_eig=ev.min(1), Sigma=Sig, d=d)

def roundtrip(hdr, app, S, path):
    """official PLY write (as the merger exports) + read"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L.store_ply(path, hdr, S['mu'], np.clip(S['op'], 0, 1).astype(np.float32), S['sc'], S['q'], S['sh'], app)
    _, mu, op, sc, q, sh, _ = L.read_ply(path); return dict(mu=mu, sc=sc, q=q, op=op, sh=sh)

def take(S, i): return {k: S[k][i] for k in KEYS}
def cat(*S): return {k: np.concatenate([x[k] for x in S]) for k in KEYS}
def cov(sc, q):
    R = quat_to_rotmat_batch(q).astype(np.float64); return (R * (sc.astype(np.float64) ** 2)[:, None, :]) @ R.transpose(0, 2, 1)

def merge_errors(P, A, B):
    """official forward merge of the reloaded children against the parent (covariances, not quaternions)"""
    m = dict(zip(KEYS, moment_matching(*[A[k] for k in KEYS], *[B[k] for k in KEYS])))
    S0, S1 = cov(P['sc'], P['q']), cov(m['sc'], m['q']); tr = np.trace(S0, axis1=1, axis2=2)
    return dict(mu=np.linalg.norm(m['mu'] - P['mu'], axis=1) / np.sqrt(tr), sigma=np.linalg.norm(S1 - S0, axis=(1, 2)) / np.linalg.norm(S0, axis=(1, 2)),
                alpha=np.abs(m['op'] - P['op']), sh=np.abs(m['sh'] - P['sh']).max(1))

def neighbours(mu, ids, k=16):
    from scipy.spatial import cKDTree
    _, nb = cKDTree(mu).query(mu[ids], k=k + 1, workers=-1)
    return np.stack([row[row != i][:k] for row, i in zip(nb, ids)])

def whitened(P, N_mu, N_sc, N_q):
    """neighbour offsets z (n,k,3) and covariances (n,k,3,3) in each parent's whitened principal frame"""
    R, s = frame(P['sc'], P['q']); n, k = N_mu.shape[:2]; W = R.transpose(0, 2, 1) / s[:, :, None]
    z = np.einsum('nij,nkj->nki', W, N_mu.astype(np.float64) - P['mu'][:, None].astype(np.float64))
    C = cov(N_sc.reshape(-1, 3), N_q.reshape(-1, 4)).reshape(n, k, 3, 3)
    return z, W[:, None] @ C @ W[:, None].transpose(0, 1, 3, 2)

def rotations(n, seed):
    rng = np.random.default_rng(seed); q = rng.standard_normal((n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return quat_to_rotmat_batch(q.astype(np.float64)).astype(np.float64)

@torch.no_grad()
def overlap(z, C, B, chunk=4096):
    """G per parent and candidate, (n,16); also per-neighbour terms (n,16,k). Cholesky solves + log-sum-exp."""
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device='cuda'); I = torch.eye(3, dtype=torch.float64, device='cuda'); V = t(B)
    G, T = [], []
    for a in range(0, len(z), chunk):
        zz, CC = t(z[a:a + chunk]), t(C[a:a + chunk])
        def logn(x, S):
            Lc = torch.linalg.cholesky(S); y = torch.linalg.solve_triangular(Lc, x[..., None], upper=False)[..., 0]
            return -0.5 * (y * y).sum(-1) - Lc.diagonal(dim1=-1, dim2=-2).log().sum(-1) - 1.5 * math.log(2 * math.pi)
        parent = logn(zz, CC + I)                                                   # (n,k)
        inner = I - R_SPLIT ** 2 * V[:, :, None] * V[:, None, :]                    # (16,3,3)
        S = CC[:, None] + inner[None, :, None]; mu = R_SPLIT * V[None, :, None, :]; x = zz[:, None]
        child = torch.logsumexp(torch.stack([logn(x - mu, S), logn(x + mu, S)]), 0) + math.log(0.5)
        term = child - parent[:, None]; G.append(term.mean(2).cpu().numpy()); T.append(term.cpu().numpy())
    return np.concatenate(G), np.concatenate(T)

def overlap_scalar(P, i, N, B):
    """reference: the plan's formula in world coordinates, numpy, one parent"""
    R, s = frame(P['sc'][i:i + 1], P['q'][i:i + 1]); R, s = R[0], s[0]; Sig = R @ np.diag(s * s) @ R.T; C = cov(N['sc'], N['q']); out = []
    def logn(x, m, S): d = x - m; return -0.5 * d @ np.linalg.solve(S, d) - 0.5 * np.linalg.slogdet(S)[1] - 1.5 * math.log(2 * math.pi)
    mu = P['mu'][i].astype(np.float64)
    for v in B:
        d = R_SPLIT * R @ (s * v); inner = Sig - np.outer(d, d)
        out.append(np.mean([np.logaddexp(logn(x, mu + d, C[j] + inner), logn(x, mu - d, C[j] + inner)) - math.log(2) - logn(x, mu, C[j] + Sig)
                            for j, x in enumerate(N['mu'].astype(np.float64))]))
    return np.array(out)

def official_cost(A, B, n_mc=1):
    cp = L.CostParams(lam_geo=1.0, lam_sh=1.0); cp.n_mc = n_mc
    from nanogs.utils.cost import full_cost_pairs
    return full_cost_pairs(*[A[k] for k in KEYS], *[B[k] for k in KEYS], cp)

def synthetic_checks(hdr, app):
    """thin, nearly isotropic and ordinary parents through every bank axis"""
    rng = np.random.default_rng(1); shapes = dict(ordinary=(0.1, 0.05, 0.02), thin=(0.1, 0.1, 1e-5), needle=(0.1, 1e-5, 1e-5),
                                                   isotropic=(0.05, 0.05, 0.05), near_isotropic=(0.05, 0.05000001, 0.05000002), tiny=(2e-4, 1e-4, 5e-5))
    B = bank(); out = {}
    for name, s in shapes.items():
        for alpha in (0.1, 0.999999):
            q = rng.standard_normal(4).astype(np.float32); q /= np.linalg.norm(q)
            P = dict(mu=np.tile(rng.standard_normal(3).astype(np.float32), (16, 1)), sc=np.tile(np.float32(s), (16, 1)), q=np.tile(q, (16, 1)),
                     op=np.full(16, alpha, np.float32), sh=np.tile(rng.standard_normal(48).astype(np.float32) * 0.2, (16, 1)))
            A, Bm, info = split(P, B); P2 = roundtrip(hdr, app, P, f'{D}/synth/p.ply')
            A2, B2 = roundtrip(hdr, app, A, f'{D}/synth/a.ply'), roundtrip(hdr, app, Bm, f'{D}/synth/b.ply')
            e, sw = merge_errors(P2, A2, B2), merge_errors(P2, B2, A2)
            out[f'{name}_a{alpha}'] = dict(min_child_eig=float(info['min_eig'].min()), positive=bool((info['min_eig'] > 0).all()),
                                           **{k: float(v.max()) for k, v in e.items()},
                                           child_order_diff=float(max(np.abs(e[k] - sw[k]).max() for k in e)),
                                           jitter_over_1pct_of_min_eig=bool(1e-8 > 0.01 * min(s) ** 2))
    return out
