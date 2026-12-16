"""pipe.py <scene> <arm>   arm in official | B | C | Calpha   (protocol.md section 9)
Full NanoGS at the Stage 1 10% target with the frozen within-bin re-ranking. official: the unmodified official greedy on cost.
Adaptive arms: visiting order = lexsort key (bin b(c_e), score_e, c_e, edge ID), then the official greedy_pairs_from_edges and
merge_pairs. Exactness of scoring only some edges: the greedy outcome depends only on the relative order of edges that share a
splat, and bins fix the order across bins, so within-bin keys matter only for 'contested' edges (sharing a splat with another edge
of the same bin); accepted edges are also scored so that their output order (and hence the P cap and merge_pairs storage order) matches. reference=True scores every edge."""
import sys, os, json, math, time, resource, platform, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L, probe as PB, bprobe as BP
SEED, N_REF = 20261216, 2000

def contested(E, b):
    v = np.nonzero(b >= 0)[0]; nb = int(b.max()) + 1; m = len(v)
    k = np.concatenate([E[v, 0] * nb + b[v], E[v, 1] * nb + b[v]]); _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    c = cnt[inv]; out = np.zeros(len(E), bool); out[v[c[:m] > 1]] = True; out[v[c[m:] > 1]] = True; return out

def key_of(arm, t, norm):
    if arm == 'C': return PB.C_score(t, norm)
    if arm == 'B': return PB.B_score(t, norm)
    if arm == 'Calpha': return t[:, 0]
    raise ValueError(arm)

def order_of(E, w, b, key):
    v = np.nonzero(b >= 0)[0]; return v[np.lexsort((v, w[v], key[v], b[v]))]

def select(arm, A, E, w, N, P, rnd, reference=False, timing=None):
    """pairs for one round of an adaptive arm, and bookkeeping"""
    b = L.cost_bins(w); fin = np.nonzero(b >= 0)[0]
    rng = np.random.default_rng(SEED + rnd); ref = fin[np.sort(rng.choice(len(fin), min(N_REF, len(fin)), replace=False))]
    t0 = time.time(); norm = np.median(BP.score_edges(A, E[ref]), 0)
    key = np.zeros(len(E)); info = dict(norm=norm.tolist())
    if reference:
        idx = fin
    else:
        idx = np.nonzero(contested(E, b))[0]
    key[idx] = key_of(arm, BP.score_edges(A, E[idx]), norm)
    info.update(contested=int(len(idx)), score_sec=time.time() - t0)
    t1 = time.time(); order = order_of(E, w, b, key)
    if reference: pairs = L.greedy_from_order(E, order, N, P)
    else:
        # the accepted SET is exact already (only adjacent same-bin edges can change it); score the accepted edges that are not
        # contested so that every accepted edge has its true key: the official greedy then emits them in the reference order
        # (merge_pairs stores merged splats in that order) and the P cap takes the same first P
        full = L.greedy_from_order(E, order, N, None); info['greedy_sec'] = time.time() - t1
        kk = E[:, 0] * N + E[:, 1]; acc = np.searchsorted(kk, full[:, 0].astype(np.int64) * N + full[:, 1])
        sc_ = np.zeros(len(E), bool); sc_[idx] = True; extra = acc[~sc_[acc]]
        t2 = time.time(); key[extra] = key_of(arm, BP.score_edges(A, E[extra]), norm); info['score_sec'] += time.time() - t2
        info['accepted_extra_scored'] = int(len(extra)); t1 = time.time() - info['greedy_sec']
        pairs = L.greedy_from_order(E, order_of(E, w, b, key), N, P)
    info['greedy_sec'] = time.time() - t1; return pairs, info

def run(scene, arm, out_dir, reference=False, src=None, ratio=None, log=print):
    t_all = time.time(); torch.cuda.reset_peak_memory_stats()
    src = src or L.dense_ply(scene)
    ratio = ratio if ratio is not None else json.load(open(f'{L.S1}/runs/{scene}/A_0.1/merge.json'))['ratio_passed']
    hdr, mu, op, sc, q, sh, app = L.read_ply(src); N0 = int(mu.shape[0]); target = max(int(math.ceil(N0 * ratio)), 1)
    mu, sc, q, op, sh = L.prune_by_opacity(mu, sc, q, op, sh, L.NANOGS['opacity_threshold'])
    p_cap = max(1, int(L.NANOGS['merge_cap'] * N0)); cp = L.CostParams(lam_geo=1.0, lam_sh=1.0); it = 0; rounds = []
    while mu.shape[0] > target:
        N = int(mu.shape[0]); nbr = L.knn_indices(mu, k=min(max(1, L.NANOGS['k']), max(1, N - 1)))
        E = L.knn_undirected_edges(nbr); w = L.edge_costs(E, mu, sc, q, op, sh, cp)
        P = min(N - target, p_cap); t = time.time()
        off = L.greedy_pairs_from_edges(E, w, N=N, P=P); r = dict(round=it, N=N, edges=int(len(E)), P=int(P), official_greedy_sec=time.time() - t)
        if arm == 'official': pairs = off
        else:
            A = dict(mu=mu, sc=sc, q=q, op=op, sh=sh); pairs, info = select(arm, A, E.astype(np.int64), w, N, P, it, reference); r.update(info)
            so = set(map(tuple, off.tolist())); r['changed_frac'] = float(np.mean([tuple(p) not in so for p in pairs.tolist()]))
        assert len(pairs) <= P and len(np.unique(pairs)) == 2 * len(pairs)
        r['pairs'] = int(len(pairs)); r['pairs_arr'] = pairs; rounds.append(r)
        log(f'{scene} {arm} round {it}: N {N} pairs {len(pairs)} ' + ' '.join(f'{k} {v:.3g}' for k, v in r.items() if k in ('changed_frac', 'score_sec', 'contested')))
        mu2 = L.merge_pairs(mu, sc, q, op, sh, pairs); assert mu2[0].shape[0] == N - len(pairs)
        mu, sc, q, op, sh = mu2; it += 1
    op = np.clip(op, 0.0, 1.0).astype(np.float32); os.makedirs(out_dir, exist_ok=True); ply = f'{out_dir}/point_cloud.ply'
    L.store_ply(ply, hdr, mu, op, sc, q, sh, app); sec = time.time() - t_all
    rec = dict(scene=scene, arm=arm, reference=reference, N0=N0, K_target=target, K=int(mu.shape[0]), sec=sec,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
               host=dict(cpu=platform.processor() or platform.machine(), nproc=os.cpu_count(), loadavg_end=os.getloadavg(),
                         gpu=torch.cuda.get_device_name(0)), ply=ply, sha=L.sha(ply), bytes=os.path.getsize(ply),
               rounds=[{k: v for k, v in r.items() if k != 'pairs_arr'} for r in rounds])
    np.savez_compressed(f'{out_dir}/pairs.npz', **{f'round{r["round"]}': r['pairs_arr'] for r in rounds})
    json.dump(rec, open(f'{out_dir}/encode.json', 'w'), indent=1, default=float); return rec

if __name__ == '__main__':
    scene, arm = sys.argv[1], sys.argv[2]
    rec = run(scene, arm, f'{L.AMP}/{scene}/full/{arm}')
    if arm == 'official': rec['identical_to_stage1'] = rec['sha'] == L.sha(L.official_ply(scene)); json.dump(rec, open(f'{L.AMP}/{scene}/full/{arm}/encode.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in rec.items() if k != 'rounds'}, default=float))
