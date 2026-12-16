"""mlib.py: adaptive-merge pilot library. Instrumented re-run of the pinned official NanoGS loop (saliteta/NanoGS cc64a75,
nanogs.simplification.simplify) in which every numeric step calls the official function; per-round capture of the selected pairs
and full scene snapshots; the frozen near-tie binning; single-merge construction G_e. See protocol.md.

Conventions (official): activated attributes mu (3), linear scale (3), unit quaternion wxyz (4), alpha (1), raw SH (48);
edges = unique undirected kNN(k=16) union edges with u < v, sorted lexicographically by np.unique; the edge index is the stable
pair ID, and the official greedy (stable mergesort on cost) breaks equal costs by that ID."""
import os, sys, json, math, time, hashlib, numpy as np
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'
for p in (f'{S1}/third_party/nanogs_saliteta/src', S1, f'{S1}/third_party/gs_official'):
    if p not in sys.path: sys.path.insert(0, p)
from nanogs.simplification import knn_indices, knn_undirected_edges, edge_costs, greedy_pairs_from_edges, prune_by_opacity
from nanogs.utils.merge import merge_pairs, moment_matching
from nanogs.utils.ply_utils import read_ply, store_ply
from nanogs.utils.params import RunParams, CostParams
AMP = f'{S1}/amp'
NANOGS = dict(k=16, merge_cap=0.5, opacity_threshold=0.1, lam_geo=1.0, lam_sh=1.0)
NANOGS_REV = 'saliteta/NanoGS cc64a752b5def8d17f9992216bfbb9e533f8364f'
BIN_H = 1e-3            # frozen near-tie bin width, in units of the within-round cost CDF (see protocol.md)
KEYS = ('mu', 'sc', 'q', 'op', 'sh')

def dense_ply(scene): return f'{S1}/data/models/{scene}/point_cloud/iteration_30000/point_cloud.ply'
def official_ply(scene): return f'{S1}/runs/{scene}/A_0.1/point_cloud.ply'
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- near-tie bins (frozen)
def cost_bins(w, h=BIN_H):
    """bin index per edge: floor(F(c_e) / h), F = (number of finite costs strictly below c_e) / (number of finite costs).
    Equal costs share a rank and so always share a bin; bins are monotone in cost. Non-finite costs -> -1 (excluded, as officially)."""
    b = np.full(w.shape[0], -1, np.int64); v = np.isfinite(w); wv = w[v]; s = np.sort(wv, kind='mergesort')
    r = np.searchsorted(s, wv, side='left'); b[v] = np.floor(r / len(wv) / h).astype(np.int64); return b

def binned_order(w, key2=None, h=BIN_H):
    """edge visiting order for the greedy: (bin, key2, stable pair ID). key2 = official cost when the scorer is disabled
    (reproduces the official order exactly, since bins are monotone in cost), else the adaptive score (lower = merge first)."""
    b = cost_bins(w, h); v = np.nonzero(b >= 0)[0]
    k2 = (w if key2 is None else key2)[v]
    return v[np.lexsort((v, k2, b[v]))]

def greedy_from_order(edges, order, N, P):
    """official greedy_pairs_from_edges driven by a surrogate key = position in `order` (so the official code does the matching)"""
    key = np.full(edges.shape[0], np.inf); key[order] = np.arange(len(order), dtype=np.float64)
    return greedy_pairs_from_edges(edges, key, N=N, P=P)

# ---------------------------------------------------------------- instrumented official loop
def run(scene, out_ply, mode='official', scorer=None, snap_dir=None, log=print):
    """mode 'official': pairs = greedy_pairs_from_edges(edges, w) exactly as simplify();
    mode 'binned': pairs from binned_order(w, key2) with key2 = scorer(round, state, edges, w) or None (scorer disabled).
    Records per round: N, |edges|, P, |pairs|, sha of pairs; optionally snapshots the round's input state, edges, costs, pairs."""
    ratio = json.load(open(f'{S1}/runs/{scene}/A_0.1/merge.json'))['ratio_passed']
    rp = RunParams(ratio=ratio, merge_cap=NANOGS['merge_cap'], k=NANOGS['k'], opacity_threshold=NANOGS['opacity_threshold'])
    cp = CostParams(lam_geo=NANOGS['lam_geo'], lam_sh=NANOGS['lam_sh'])
    t0 = time.time()
    hdr, mu, op, sc, q, sh, app_names = read_ply(dense_ply(scene)); N0 = int(mu.shape[0])
    target = max(int(math.ceil(N0 * rp.ratio)), 1)
    thr = float(min(rp.opacity_threshold, np.median(op)))
    mu, sc, q, op, sh = prune_by_opacity(mu, sc, q, op, sh, rp.opacity_threshold)
    rec = dict(scene=scene, mode=mode, scorer=None if scorer is None else getattr(scorer, '__name__', 'scorer'), nanogs=NANOGS_REV,
               settings=NANOGS, ratio=ratio, N0=N0, target=target, prune_threshold=thr, after_prune=int(mu.shape[0]), rounds=[])
    p_cap = max(1, int(rp.merge_cap * N0)); it = 0
    while mu.shape[0] > target:
        N = int(mu.shape[0]); k_eff = min(max(1, rp.k), max(1, N - 1))
        nbr = knn_indices(mu, k=k_eff); edges = knn_undirected_edges(nbr); w = edge_costs(edges, mu, sc, q, op, sh, cp)
        merges_needed = N - target; P = min(merges_needed, p_cap) if merges_needed > 0 else None
        if mode == 'official': pairs = greedy_pairs_from_edges(edges, w, N=N, P=P)
        else:
            key2 = None if scorer is None else scorer(it, dict(mu=mu, sc=sc, q=q, op=op, sh=sh), edges, w)
            pairs = greedy_from_order(edges, binned_order(w, key2), N, P)
        if pairs.shape[0] == 0: raise RuntimeError('no pairs (official loop would spin)')
        r = dict(round=it, N=N, edges=int(edges.shape[0]), finite=int(np.isfinite(w).sum()), P=int(P), pairs=int(pairs.shape[0]),
                 pairs_sha=hashlib.sha256(np.ascontiguousarray(pairs).tobytes()).hexdigest(), sec=time.time() - t0)
        if snap_dir:
            d = f'{snap_dir}/round{it}'; os.makedirs(d, exist_ok=True)
            for k_, a in dict(mu=mu, sc=sc, q=q, op=op, sh=sh, edges=edges, w=w, pairs=pairs).items(): np.save(f'{d}/{k_}.npy', a)
        rec['rounds'].append(r); log(f'round {it}: N {N} edges {r["edges"]} P {P} pairs {r["pairs"]} {r["sec"]:.0f}s')
        mu2, sc2, q2, op2, sh2 = merge_pairs(mu, sc, q, op, sh, pairs)
        assert mu2.shape[0] == N - pairs.shape[0]                                              # each merge removes exactly one splat
        mu, sc, q, op, sh = mu2, sc2, q2, op2, sh2; it += 1
    op = np.clip(op, 0.0, 1.0).astype(np.float32)
    os.makedirs(os.path.dirname(out_ply), exist_ok=True); store_ply(out_ply, hdr, mu, op, sc, q, sh, app_names)
    rec.update(K=int(mu.shape[0]), sec=time.time() - t0, out=out_ply, out_sha=sha(out_ply)); return rec

# ---------------------------------------------------------------- one merge
def load_round(scene, r):
    d = f'{AMP}/{scene}/snap/round{r}'
    return {k: np.load(f'{d}/{k}.npy', mmap_mode='r') for k in KEYS + ('edges', 'w', 'pairs')}

def merged(S, i, j):
    """exact official replacement m_e = moment_matching(i, j) (operand order i<j, as merge_pairs passes pairs[:,0], pairs[:,1])"""
    a = [np.asarray(S[k][[i]]) for k in KEYS]; b = [np.asarray(S[k][[j]]) for k in KEYS]
    return dict(zip(KEYS, moment_matching(*a, *b)))

def apply_one(S, i, j):
    """G_e = (G minus {i, j}) plus {m_e} through the official merge_pairs with the single pair; returns arrays and m_e"""
    out = merge_pairs(*[np.asarray(S[k]) for k in KEYS], np.array([[i, j]], np.int32))
    assert out[0].shape[0] == S['mu'].shape[0] - 1
    return dict(zip(KEYS, out))
