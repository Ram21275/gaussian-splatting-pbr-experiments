"""alib.py: assignment-pilot library. NanoGS merge trees (instrumented official run), exact replay with the official pairwise
operator, per-leaf chain recompute for exchanges, and GPU model construction identical to loading the exported PLY.
Activated attributes follow NanoGS: mu (3), linear scale (3), unit quaternion wxyz (4), alpha (1), raw SH/appearance (48)."""
import os, sys, json, math, numpy as np
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'
for p in (f'{S1}/third_party/nanogs_saliteta/src', S1, f'{S1}/third_party/gs_official'):
    if p not in sys.path: sys.path.insert(0, p)
from nanogs.simplification import knn_indices, knn_undirected_edges, edge_costs, greedy_pairs_from_edges, prune_by_opacity
from nanogs.utils.merge import merge_pairs, moment_matching
from nanogs.utils.ply_utils import read_ply, store_ply
from nanogs.utils.splat_utils import logit
AROOT = f'{S1}/assign'
FIELD_NAMES = ['x', 'y', 'z'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)] + ['opacity'] + \
              [f'f_dc_{i}' for i in range(3)] + [f'f_rest_{i}' for i in range(45)]
NANOGS = dict(k=16, merge_cap=0.5, opacity_threshold=0.1, lam_geo=1.0, lam_sh=1.0)

def dense_ply(scene): return f'{S1}/data/models/{scene}/point_cloud/iteration_30000/point_cloud.ply'

# ---------------------------------------------------------------- instrumented official run
def build_tree(scene):
    """Re-runs nanogs.simplification.simplify (pinned cc64a75) with id tracking; every numeric step calls the official function.
    Returns the tree record and the official output arrays (activated, before the final clip)."""
    from nanogs.utils.params import RunParams, CostParams
    ratio = json.load(open(f'{S1}/runs/{scene}/A_0.1/merge.json'))['ratio_passed']
    rp = RunParams(ratio=ratio, merge_cap=NANOGS['merge_cap'], k=NANOGS['k'], opacity_threshold=NANOGS['opacity_threshold'])
    cp = CostParams(lam_geo=NANOGS['lam_geo'], lam_sh=NANOGS['lam_sh'])
    hdr, mu, op, sc, q, sh, app_names = read_ply(dense_ply(scene))
    assert app_names == FIELD_NAMES[11:], app_names[:5]
    N0 = int(mu.shape[0]); target = max(int(math.ceil(N0 * rp.ratio)), 1)
    thr = min(rp.opacity_threshold, np.median(op)); keep_idx = np.nonzero(op >= thr)[0]           # official prune rule, with indices
    mu, sc, q, op, sh = prune_by_opacity(mu, sc, q, op, sh, rp.opacity_threshold)                    # official call (arrays)
    assert mu.shape[0] == len(keep_idx)
    L = len(keep_idx); ids = np.arange(L, dtype=np.int64); nxt = L; children, level = [], []
    p_cap = max(1, int(rp.merge_cap * N0)); it = 0; npairs = []
    while mu.shape[0] > target:
        N = int(mu.shape[0]); k_eff = min(max(1, rp.k), max(1, N - 1))
        nbr = knn_indices(mu, k=k_eff); edges = knn_undirected_edges(nbr); w = edge_costs(edges, mu, sc, q, op, sh, cp)
        merges_needed = N - target; P = min(merges_needed, p_cap) if merges_needed > 0 else None
        pairs = greedy_pairs_from_edges(edges, w, N=N, P=P)
        if pairs.shape[0] == 0: raise RuntimeError('no pairs (official loop would spin)')
        new = np.arange(nxt, nxt + len(pairs), dtype=np.int64); nxt += len(pairs)
        children.append(np.stack([ids[pairs[:, 0]], ids[pairs[:, 1]]], 1)); level.append(np.full(len(pairs), it, np.int16))
        used = np.zeros(N, bool); used[pairs[:, 0]] = True; used[pairs[:, 1]] = True
        ids = np.concatenate([ids[np.nonzero(~used)[0]], new])                                      # same order as merge_pairs output
        mu, sc, q, op, sh = merge_pairs(mu, sc, q, op, sh, pairs); npairs.append(int(len(pairs))); it += 1
    assert len(ids) == mu.shape[0]
    T = dict(scene=scene, N0=N0, target=target, L=L, keep_idx=keep_idx.astype(np.int64), threshold=float(thr),
             children=np.concatenate(children), level=np.concatenate(level), roots=ids, npairs=np.array(npairs))
    return T, (mu, sc, q, op, sh), hdr

def save_tree(T, path): np.savez(path, **{k: v for k, v in T.items() if k != 'scene'}, scene=T['scene'])
def load_tree(path):
    z = np.load(path); return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}

# ---------------------------------------------------------------- leaves, tree helpers
def leaves(scene, T):
    hdr, mu, op, sc, q, sh, app = read_ply(dense_ply(scene)); k = T['keep_idx']
    return hdr, dict(mu=mu[k], sc=sc[k], q=q[k], op=op[k], sh=sh[k])

KEYS = ('mu', 'sc', 'q', 'op', 'sh')
def mm(a, b):
    """official pairwise operator on dicts of arrays"""
    r = moment_matching(a['mu'], a['sc'], a['q'], a['op'], a['sh'], b['mu'], b['sc'], b['q'], b['op'], b['sh'])
    return dict(zip(KEYS, r))
def take(D, idx): return {k: D[k][idx] for k in KEYS}

class Tree:
    def __init__(self, T, leaf):
        self.T, self.leaf, self.L = T, leaf, T['L']
        self.ch = T['children']; self.n_int = len(self.ch); self.n = self.L + self.n_int
        self.parent = np.full(self.n, -1, np.int64); self.which = np.zeros(self.n, np.int8)      # which child slot (0/1) of the parent
        nid = np.arange(self.L, self.n)
        self.parent[self.ch[:, 0]] = nid; self.parent[self.ch[:, 1]] = nid; self.which[self.ch[:, 1]] = 1
        self.roots = T['roots']; self.K = len(self.roots)
        self.row_of = np.full(self.n, -1, np.int64); self.row_of[self.roots] = np.arange(self.K)
        # ancestor chains of every leaf slot (padded -1) and the final row of each slot
        D = int(T['level'].max()) + 1 if self.n_int else 0; anc = np.full((self.L, D), -1, np.int64); cur = np.arange(self.L)
        for d in range(D):
            p = np.where(cur >= 0, self.parent[np.maximum(cur, 0)], -1); anc[:, d] = p; cur = p
        self.anc = anc; top = np.arange(self.L).copy()
        for d in range(D): top = np.where(anc[:, d] >= 0, anc[:, d], top)
        self.slot_row = self.row_of[top]; assert (self.slot_row >= 0).all()
        self.slot_member = np.arange(self.L); self.member_slot = np.arange(self.L)
        self.NP = None

    def replay(self):
        """all node values with the official operator, pass by pass (same batches as merge_pairs) -> NP, root arrays"""
        NP = {k: np.empty((self.n,) + self.leaf[k].shape[1:], np.float32) for k in KEYS}
        for k in KEYS: NP[k][:self.L] = self.leaf[k][self.slot_member]
        lv = self.T['level']
        for p in range(int(lv.max()) + 1 if self.n_int else 0):
            sel = np.nonzero(lv == p)[0]; c = self.ch[sel]
            r = mm(take(NP, c[:, 0]), take(NP, c[:, 1]))
            for k in KEYS: NP[k][self.L + sel] = r[k]
        self.NP = NP; return take(NP, self.roots)

    def chains(self, slots, members):
        """value of every node on the chain from each slot to its root when that slot holds `members` (all other nodes as in NP).
        Exact for any set of chains in distinct trees. Returns (list of (node ids, values) per step, root rows, root values)."""
        cur = take(self.leaf, members); steps = [(slots.copy(), {k: cur[k].copy() for k in KEYS})]; node = slots.copy()
        root_val = {k: cur[k].copy() for k in KEYS}
        for d in range(self.anc.shape[1]):
            par = self.anc[slots, d]; a = np.nonzero(par >= 0)[0]
            if len(a) == 0: break
            pa = par[a]; c = self.ch[pa - self.L]; w = self.which[node[a]]
            sib = np.where(w == 0, c[:, 1], c[:, 0]); s = take(self.NP, sib); x = take(cur, a)
            first = {k: np.where((w == 0).reshape((-1,) + (1,) * (x[k].ndim - 1)), x[k], s[k]) for k in KEYS}
            second = {k: np.where((w == 0).reshape((-1,) + (1,) * (x[k].ndim - 1)), s[k], x[k]) for k in KEYS}
            r = mm(first, second)
            for k in KEYS: cur[k][a] = r[k]; root_val[k][a] = r[k]
            node[a] = pa; steps.append((pa, r))
        return steps, self.slot_row[slots], root_val

    def commit(self, slots, members):
        steps, rows, val = self.chains(slots, members)
        for ids, v in steps:
            for k in KEYS: self.NP[k][ids] = v[k]
        self.slot_member[slots] = members; self.member_slot[members] = slots
        return rows, val

# ---------------------------------------------------------------- raw parameters, GPU model, export
def to_raw(V):
    """activated -> the 59 stored values exactly as `simplify` + `store_ply` write them (opacity clipped to [0,1], logit eps 1e-6)"""
    op = np.clip(V['op'], 0.0, 1.0).astype(np.float32)
    return np.concatenate([V['mu'].astype(np.float32), np.log(np.maximum(V['sc'], 1e-12)).astype(np.float32), V['q'].astype(np.float32),
                           logit(op).astype(np.float32)[:, None], V['sh'].astype(np.float32)], 1)

def export(path, hdr, V):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store_ply(path, hdr, V['mu'], np.clip(V['op'], 0.0, 1.0).astype(np.float32), V['sc'], V['q'], V['sh'], FIELD_NAMES[11:])

def read_raw(path):
    from plyfile import PlyData
    v = PlyData.read(path)['vertex'].data; return np.stack([np.asarray(v[f], dtype=np.float32) for f in FIELD_NAMES], 1)

def set_model(g, R, grad=False):
    """fill an official GaussianModel from raw (K,59) float32 CUDA tensor, laid out exactly as GaussianModel.load_ply does"""
    import torch
    K = R.shape[0]; P = lambda t: torch.nn.Parameter(t.contiguous().requires_grad_(grad))
    g._xyz = P(R[:, :3].clone()); g._scaling = P(R[:, 3:6].clone()); g._rotation = P(R[:, 6:10].clone()); g._opacity = P(R[:, 10:11].clone())
    g._features_dc = P(R[:, 11:14].reshape(K, 3, 1).transpose(1, 2).clone()); g._features_rest = P(R[:, 14:].reshape(K, 3, 15).transpose(1, 2).clone())
    g.active_sh_degree = g.max_sh_degree
    return g

def grad59(g):
    """gradients of the raw stored parameters, in FIELD_NAMES order"""
    import torch
    K = g._xyz.shape[0]
    return torch.cat([g._xyz.grad, g._scaling.grad, g._rotation.grad, g._opacity.grad, g._features_dc.grad.transpose(1, 2).reshape(K, 3),
                      g._features_rest.grad.transpose(1, 2).reshape(K, 45)], 1)

def s1_cpu_images():
    """import s1 with camera images kept in host memory (data_device='cpu'); renders are identical, GPU memory is lower"""
    import s1
    if not getattr(s1, '_cpu_patch', False):
        _cfg = s1.cfg
        def cfg(scene):
            a = _cfg(scene); a.data_device = 'cpu'; return a
        s1.cfg = cfg; s1._cpu_patch = True
    return s1
