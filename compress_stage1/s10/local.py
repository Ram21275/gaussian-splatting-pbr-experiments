"""local.py <scene> smoke|full : the local diagnostic (protocol.md)."""
import sys, os, json, time, math, numpy as np, torch
import torch.nn.functional as Fn
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.append(f'{H}/../s3'); sys.path.append(f'{H}/../s8')
from invsplit import *
from alib import Tree, load_tree, leaves, to_raw, export, read_raw
from labels import terms, linear
from diag import Rend

def trace(scene, ids_wanted=None):
    """replay the recorded 10% trace with the official operator; verify against the 10% asset; return tree"""
    T = load_tree(f'{L.S1}/assign/{scene}/tree.npz'); hdr, leaf = leaves(scene, T); tr = Tree(T, leaf); V = tr.replay()
    p = f'{D}/{scene}/replay.ply'; export(p, hdr, V); same = np.array_equal(read_raw(p), read_raw(L.official_ply(scene))); os.remove(p)
    assert same, 'trace does not reproduce the 10% asset'
    return tr

def sample(tr, P, n):
    """n merge outputs, round-robin over (spatial block x volume quartile) strata"""
    rng = np.random.default_rng(SEED); roots = tr.roots; merged = np.nonzero(roots >= tr.L)[0]
    lo, hi = np.percentile(P['mu'], 1, 0), np.percentile(P['mu'], 99, 0)
    c = np.clip(((P['mu'][merged] - lo) / (hi - lo) * 4).astype(int), 0, 3); block = c[:, 0] * 16 + c[:, 1] * 4 + c[:, 2]
    vol = np.log(P['sc'][merged].astype(np.float64)).sum(1); size = np.searchsorted(np.quantile(vol, [.25, .5, .75]), vol)
    strata = {}
    for r, b, s in zip(merged, block, size): strata.setdefault((int(b), int(s)), []).append(int(r))
    keys = sorted(strata); rng.shuffle(keys)
    for k in keys: rng.shuffle(strata[k])
    out = []
    while len(out) < n:
        for k in keys:
            if strata[k] and len(out) < n: out.append((strata[k].pop(), k[0], k[1]))
    return out, len(merged)

class Buf:
    """the 10% scene on the GPU with two spare slots; put() replaces one parent by one or two splats"""
    def __init__(self, R, S):
        self.R = R; self.n = len(S['mu']); pad = {k: np.zeros((2,) + S[k].shape[1:], np.float32) for k in KEYS}
        pad['sc'] += 1e-6; pad['q'][:, 0] = 1
        R.b = self.pack(cat(S, pad)); self.b = R.b
    def pack(self, S):
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device='cuda'); n = len(S['mu'])
        q = S['q'] / np.linalg.norm(S['q'], axis=1, keepdims=True); sh = S['sh']
        shs = np.concatenate([sh[:, :3, None], sh[:, 3:].reshape(n, 3, 15)], 2).transpose(0, 2, 1)
        return dict(mu=t(S['mu']), sc=t(S['sc']), q=t(q.astype(np.float32)), op=t(np.clip(S['op'], 0, 1)[:, None].astype(np.float32)), shs=t(shs.astype(np.float32)))
    def put(self, parent, repl=None):
        """repl None: parent unchanged; [] : parent removed; packed dict: parent removed, repl in the spare slots"""
        self.restore(); self.parent = parent
        if repl is None: return
        self.saved_op = self.b['op'][parent].clone(); self.b['op'][parent] = 0; self.dirty = True
        for k in self.b:
            if len(repl): self.b[k][self.n:self.n + len(repl[k])] = repl[k]
    def restore(self):
        if getattr(self, 'dirty', False):
            self.b['op'][self.parent] = self.saved_op; self.b['op'][self.n:] = 0; self.dirty = False

def candidates(hdr, app, P, B, tag):
    """all 16 candidate children of each parent, after the official PLY round trip: two dicts of n*16 rows"""
    rep = {k: np.repeat(P[k], 16, axis=0) for k in KEYS}; v = np.tile(B, (len(P['mu']), 1))
    A, Bm, info = split(rep, v)
    return rep, roundtrip(hdr, app, A, f'{D}/{tag}_a.ply'), roundtrip(hdr, app, Bm, f'{D}/{tag}_b.ply'), info

@torch.no_grad()
def main(scene, mode):
    n = 12 if mode == 'smoke' else 128; t0 = time.time(); os.makedirs(f'{D}/{scene}', exist_ok=True)
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.official_ply(scene)); S = dict(mu=mu, sc=sc, q=q, op=op, sh=sh)
    tr = trace(scene); assert len(tr.roots) == len(mu); picked, n_merged = sample(tr, S, n)
    ids = np.array([p[0] for p in picked]); P = take(S, ids); nodes = tr.roots[ids] - tr.L
    true = [{k: tr.NP[k][tr.ch[nodes, s]] for k in KEYS} for s in (0, 1)]
    B = bank(); rep, CA, CB, info = candidates(hdr, app, P, B, f'{scene}/{mode}_cand')
    err = merge_errors(rep, CA, CB); sw = merge_errors(rep, CB, CA)
    checks = dict(positive=bool((info['min_eig'] > 0).all()), min_child_eig=float(info['min_eig'].min()),
                  roundtrip={k: dict(median=float(np.median(v)), p99=float(np.quantile(v, .99)), max=float(v.max())) for k, v in err.items()},
                  child_order_max_diff=float(max(np.abs(err[k] - sw[k]).max() for k in err)),
                  clamps=dict(jitter_over_1pct_of_parent_min_eig=float((1e-8 > 0.01 * (P['sc'].min(1).astype(np.float64)) ** 2).mean()),
                              child_eig_floor_1e18=int((info['min_eig'] < 1e-18).sum()), parent_alpha_ge_1m1e6=float((P['op'] >= 1 - 2e-6).mean())))
    # selectors
    nb = neighbours(S['mu'], ids); N = {k: S[k][nb] for k in KEYS}; z, C = whitened(P, N['mu'], N['sc'], N['q'])
    G, Gterm = overlap(z, C, B)
    ref = np.stack([overlap_scalar(P, i, take(S, nb[i]), B) for i in range(min(4, n))])
    checks['overlap_batched_vs_scalar_max_abs'] = float(np.abs(ref - G[:len(ref)]).max()); checks['overlap_scale'] = float(np.abs(ref).max())
    rot = []
    for s in range(3):
        Q = rotations(n, SEED + 100 + s); rot.append(overlap(np.einsum('nij,nkj->nki', Q, z), Q[:, None] @ C @ Q[:, None].transpose(0, 1, 3, 2), B)[0].argmax(1))
    cost = official_cost(CA, CB).reshape(n, 16).astype(np.float64)
    spread = cost.max(1) - cost.min(1); m = min(200, n); hi = official_cost(take(CA, slice(0, 16 * m)), take(CB, slice(0, 16 * m)), 4096).reshape(m, 16)
    checks['official_cost'] = dict(median_spread_1_sample=float(np.median(spread)), near_tie_frac_spread_lt_1e3=float((spread < 1e-3).mean()),
                                   median_spread_4096=float(np.median(hi.max(1) - hi.min(1))), argmin_agreement_1_vs_4096=float((cost[:m].argmin(1) == hi.argmin(1)).mean()))
    rng = np.random.default_rng(SEED + 1)
    choice = dict(random=rng.integers(0, 16, n), longest=np.zeros(n, int), cost=cost.argmin(1), real=G.argmax(1), rot0=rot[0], rot1=rot[1], rot2=rot[2])
    # renders
    R = Rend(scene); order = np.random.default_rng(SEED).permutation(len(R.cams)); buf = Buf(R, S)
    PT = [torch.zeros(0)] * 0; rows = []; images = {}
    for k in range(n):
        ph = torch.tensor([*P['mu'][k], 1.0], device='cuda', dtype=torch.float32); cams = []
        for ci in order:
            c = R.cams[ci]; v = ph @ c.world_view_transform; x = ph @ c.full_proj_transform
            if float(v[2]) > 0.2 and abs(float(x[0])) <= float(x[3]) and abs(float(x[1])) <= float(x[3]): cams.append(int(ci))
            if len(cams) == 4: break
        i = int(ids[k]); alts = [None, buf.pack(cat(take(true[0], slice(k, k + 1)), take(true[1], slice(k, k + 1))))]
        alts += [buf.pack(cat(take(CA, slice(k * 16 + c, k * 16 + c + 1)), take(CB, slice(k * 16 + c, k * 16 + c + 1)))) for c in range(16)]
        buf.put(i, None); base = [R.render(ci) for ci in cams]
        buf.put(i, []); gone = [R.render(ci) for ci in cams]; visible = any(not torch.equal(a, b) for a, b in zip(base, gone))
        buf.put(i, alts[1]); target = [linear(R.render(ci)) for ci in cams]
        E = np.zeros(18); Eg = np.zeros(18); Ep = np.zeros(18)
        for a, repl in enumerate(alts):
            buf.put(i, repl)
            for ci, T, b0 in zip(cams, target, base):
                I = R.render(ci); m_, g_ = terms(linear(I) - T); E[a] += m_ / len(cams); Eg[a] += g_ / 0.25 / len(cams)
                Ep[a] += float(((linear(I) - linear(b0)) ** 2).mean()) / len(cams)
        buf.restore()
        if k == 0: assert torch.equal(R.render(cams[0]), base[0]), 'restore or determinism failed'
        row = dict(scene=scene, k=k, splat=i, block=picked[k][1], size_quartile=picked[k][2], cams=cams, visible=visible, E_parent=E[0], E_true=E[1],
                   Eg_parent=Eg[0], Eg_true=Eg[1], E_bank=E[2:].tolist(), Eg_bank=Eg[2:].tolist(), change_vs_parent=Ep[2:].tolist(),
                   oracle=int(E[2:].argmin()), G=G[k].tolist(), cost=cost[k].tolist(), choice={s: int(c[k]) for s, c in choice.items()},
                   top_neighbour_share=float(Gterm[k, choice['real'][k]].max() / max(np.abs(Gterm[k, choice['real'][k]]).sum(), 1e-300)))
        rows.append(row)
    checks['sec'] = time.time() - t0; checks['merged_parents_available'] = n_merged
    json.dump(dict(scene=scene, mode=mode, checks=checks, rows=rows), open(f'{D}/{scene}/{mode}.json', 'w'), default=float)
    Eb = np.array([r['E_bank'] for r in rows]); Ep = np.array([r['E_parent'] for r in rows])
    print(scene, mode, json.dumps(checks, default=float))
    print(scene, mode, 'invisible', sum(not r['visible'] for r in rows), 'sum E parent %.3e true %.3e oracle %.3e' % (Ep.sum(), sum(r['E_true'] for r in rows), Eb.min(1).sum()),
          ' '.join('%s %.3e' % (s, Eb[np.arange(n), c].sum()) for s, c in choice.items()), f'{time.time() - t0:.0f}s')

if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
