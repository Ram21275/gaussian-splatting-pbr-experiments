"""fuse.py <scene> <arm B|C|D> <frac> : bounded many-to-one fusion with stored leaf moments (protocol.md).
Also: fuse.py calib  (k_D from bicycle first-round work)."""
import sys, os, json, time, math, ctypes, subprocess, resource, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{H}/../s7')
import mlib as L
D = f'{L.S1}/mfuse'; SEED = 20261224; CHUNK = 500_000; KEYS = L.KEYS
TRI = ((0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2))                                        # symmetric 3x3 as 6 numbers

def clib():
    so = f'{D}/greedy.so'; os.makedirs(D, exist_ok=True)
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(f'{H}/greedy.c'):
        subprocess.run([os.environ.get('CC', 'gcc'), '-O2', '-shared', '-fPIC', '-o', so, f'{H}/greedy.c'], check=True)
    f = ctypes.CDLL(so).greedy; P = np.ctypeslib.ndpointer
    f.restype = ctypes.c_int64; f.argtypes = [P(np.int32), P(np.int64), ctypes.c_int64, P(np.uint8), ctypes.c_int64, P(np.int64)]
    return f

def rot(q):
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12); w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)

def logdet6(c):
    a, b, c_, d, e, f = c.unbind(-1)
    det = a * (d * f - e * e) - b * (b * f - e * c_) + c_ * (b * e - d * c_)
    return det.clamp_min(1e-300).log()

def leaf_stats(S):
    """group statistics of singleton groups: W, m, C (centered, 6), f (48), T, l, ld = logdet(C/W)"""
    n = len(S['mu']); t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device='cuda').double()
    out = dict(W=[], m=[], C=[], f=[], T=[], l=[], ld=[])
    for k in range(0, n, CHUNK):
        s = slice(k, k + CHUNK); sc = t(S['sc'][s]); a = t(S['op'][s]); R = rot(t(S['q'][s]))
        W = (2 * math.pi) ** 1.5 * a * sc.prod(1) + 1e-12
        Sig = (R * (sc * sc + 1e-8)[:, None, :]) @ R.transpose(1, 2); C = Sig[:, TRI[0], TRI[1]] * W[:, None]
        out['W'].append(W); out['m'].append(t(S['mu'][s])); out['C'].append(C); out['f'].append(t(S['sh'][s]))
        out['T'].append(torch.zeros_like(W)); out['l'].append(torch.log1p(-a.clamp(0, 1 - 1e-12))); out['ld'].append(logdet6(C / W[:, None]))
    return {k: torch.cat(v) for k, v in out.items()}

def union(G, idx, full=False):
    """idx (n, b) items -> union statistics (parallel-axis updates) and the increments dE_g, dE_f"""
    W = G['W'][idx]; Wu = W.sum(1); p = W / Wu[:, None]
    m = G['m'][idx]; mu = (p[:, :, None] * m).sum(1); d = m - mu[:, None]
    C = (G['C'][idx] + W[:, :, None] * d[:, :, TRI[0]] * d[:, :, TRI[1]]).sum(1)
    f = G['f'][idx]; fu = (p[:, :, None] * f).sum(1); dT = (W * ((f - fu[:, None]) ** 2).sum(2)).sum(1)
    ld = logdet6(C / Wu[:, None]); dg = 0.5 * (Wu * ld - (W * G['ld'][idx]).sum(1))
    if not full: return dg, dT
    return dict(W=Wu, m=mu, C=C, f=fu, T=G['T'][idx].sum(1) + dT, l=G['l'][idx].sum(1), ld=ld)

def params(G):
    """official-format activated parameters of the current items (numpy, float32)"""
    out = dict(mu=[], sc=[], q=[], op=[], sh=[])
    from nanogs.utils.splat_utils import rotmat_to_quat_batch
    for k in range(0, len(G['W']), CHUNK):
        s = slice(k, k + CHUNK); C = G['C'][s] / G['W'][s][:, None]
        Sig = C[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3).cpu().numpy()
        ev, V = np.linalg.eigh(Sig); ev = np.maximum(ev[:, ::-1], 1e-18); V = V[:, :, ::-1].copy()
        V[np.linalg.det(V) < 0, :, 2] *= -1
        out['mu'].append(G['m'][s].float().cpu().numpy()); out['sc'].append(np.sqrt(ev).astype(np.float32))
        out['q'].append(rotmat_to_quat_batch(V.astype(np.float32))); out['sh'].append(G['f'][s].float().cpu().numpy())
        out['op'].append((-torch.expm1(G['l'][s])).clamp(0, 1).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}

def increments(G, idx):
    dg, df = [], []
    for k in range(0, len(idx), CHUNK):
        a, b = union(G, idx[k:k + CHUNK]); dg.append(a); df.append(b)
    return torch.cat(dg), torch.cat(df)

def score_of(G, idx, lam):
    dg, df = increments(G, idx); return (dg + lam * df) / (idx.shape[1] - 1)

def graph(mu, k):
    return L.knn_undirected_edges(L.knn_indices(mu, k=min(k, len(mu) - 1)))

def lam_of(scene, G, E):
    p = f'{D}/{scene}/lambda.json'
    if os.path.exists(p): return json.load(open(p))['lam']
    ix = np.sort(np.random.default_rng(SEED).choice(len(E), min(200_000, len(E)), replace=False))
    dg, df = increments(G, torch.as_tensor(E[ix].astype(np.int64), device='cuda'))
    mg, mf = float(dg[dg > 1e-30].median()), float(df[df > 1e-30].median()); os.makedirs(f'{D}/{scene}', exist_ok=True)
    json.dump(dict(lam=mg / mf, median_dEg=mg, median_dEf=mf, edges=len(ix)), open(p, 'w')); return mg / mf

def grow(E, score, N):
    """one size-3 and one size-4 proposal per anchor, grown along the lowest-score edges; returns deduplicated (n,3), (n,4)"""
    dev = 'cuda'; Et = torch.as_tensor(E.astype(np.int64), device=dev); M = len(E)
    rank = torch.empty(M, dtype=torch.int64, device=dev); rank[torch.argsort(score, stable=True)] = torch.arange(M, device=dev)
    node = torch.cat([Et[:, 0], Et[:, 1]]); oth = torch.cat([Et[:, 1], Et[:, 0]])
    key, o = torch.sort(node * M + torch.cat([rank, rank])); oth = oth[o]; del o, node
    node = key // M; rk = key - node * M; del key
    deg = torch.bincount(node, minlength=N); start = torch.cumsum(deg, 0) - deg
    pos = torch.arange(len(node), device=dev) - start[node]; keep = pos < 4
    nb = torch.full((N, 4), -1, dtype=torch.int64, device=dev); nr = torch.full((N, 4), M, dtype=torch.int64, device=dev)
    nb[node[keep], pos[keep]] = oth[keep]; nr[node[keep], pos[keep]] = rk[keep]; del node, oth, rk, pos, keep
    grp = torch.nonzero(nb[:, 0] >= 0)[:, 0][:, None]; grp = torch.cat([grp, nb[grp[:, 0], 0][:, None]], 1)
    out = {}
    for size in (3, 4):
        cn = nb[grp].reshape(len(grp), -1); cr = nr[grp].reshape(len(grp), -1)
        inside = (cn[:, :, None] == grp[:, None, :]).any(2) | (cn < 0)
        cr = torch.where(inside, torch.full_like(cr, M), cr); best, at = cr.min(1); ok = best < M
        grp = torch.cat([grp[ok], cn[ok].gather(1, at[ok][:, None])], 1)
        out[size] = torch.unique(torch.sort(grp, 1).values, dim=0)
    return out[3], out[4]

def proposals(G, E, arm, lam):
    """{size: (idx, score)}"""
    Et = torch.as_tensor(E.astype(np.int64), device='cuda'); out = {2: (Et, score_of(G, Et, lam))}
    if arm == 'C':
        for g in grow(E, out[2][1], len(G['W'])): out[g.shape[1]] = (g, score_of(G, g, lam))
    return out

def select(P, N, remaining, greedy):
    sizes = sorted(P); score = torch.cat([P[s][1] for s in sizes])
    assert bool(torch.isfinite(score).all()), 'non-finite proposal score'
    order = torch.argsort(score, stable=True).cpu().numpy()                             # candidates are stored by (size, ID)
    cand = np.full((len(score), 4), -1, np.int32); at = 0; off = {}
    for s in sizes:
        n = len(P[s][0]); cand[at:at + n, :s] = P[s][0].cpu().numpy(); off[s] = (at, at + n); at += n
    used = np.zeros(N, np.uint8); out = np.empty(min(N // 2 + 1, remaining), np.int64)
    n = greedy(cand, order, len(order), used, remaining, out); acc = out[:n]
    # best rank of an extra proposal that was not accepted, and ranks of accepted extras
    rank = np.empty(len(order), np.int64); rank[order] = np.arange(len(order)); info = {}
    for s in sizes:
        lo, hi = off[s]; a = acc[(acc >= lo) & (acc < hi)]; mask = np.ones(hi - lo, bool); mask[a - lo] = False
        info[s] = dict(candidates=hi - lo, accepted=int(len(a)), removals=int(len(a)) * (s - 1),
                       best_rejected_rank=int(rank[lo:hi][mask].min()) if mask.any() else None,
                       median_accepted_rank=float(np.median(rank[a])) if len(a) else None)
    return cand[acc], info

def apply(G, acc):
    """untouched items keep their order, merged items follow in acceptance order (as the official merge_pairs does)"""
    used = torch.zeros(len(G['W']), dtype=torch.bool, device='cuda'); size = (acc >= 0).sum(1)
    used[torch.as_tensor(acc[acc >= 0].astype(np.int64), device='cuda')] = True; keep = torch.nonzero(~used)[:, 0]
    new = {}
    for s in (2, 3, 4):
        rows = np.nonzero(size == s)[0]
        if len(rows): new[s] = (rows, union(G, torch.as_tensor(acc[rows, :s].astype(np.int64), device='cuda'), full=True))
    out = {}
    for k in G:
        v = G[k]; merged = torch.empty((len(acc),) + v.shape[1:], dtype=v.dtype, device='cuda')
        for rows, u in new.values(): merged[torch.as_tensor(rows, device='cuda')] = u[k]
        out[k] = torch.cat([v[keep], merged])
    return out, keep, size

def direct_check(G, leaves, label, rng, n=2000):
    """recompute random output groups straight from their leaves, in order and permuted"""
    X = leaf_stats(leaves); K = len(G['W']); order = np.argsort(label, kind='stable'); start = np.searchsorted(label[order], np.arange(K + 1))
    multi = np.nonzero(np.diff(start) > 1)[0]; pick = rng.choice(multi, min(n, len(multi)), replace=False)
    worst = dict(W=0., mu=0., Sigma=0., f=0., alpha=0., perm=0.)
    for g in pick:
        ids = order[start[g]:start[g + 1]]
        def fuse(ii):
            ii = torch.as_tensor(ii.copy(), device='cuda'); W = X['W'][ii]; Wu = W.sum(); mu = (W[:, None] * X['m'][ii]).sum(0) / Wu
            d = X['m'][ii] - mu; C = (X['C'][ii] + W[:, None] * d[:, TRI[0]] * d[:, TRI[1]]).sum(0)
            return Wu, mu, C / Wu, (W[:, None] * X['f'][ii]).sum(0) / Wu, -torch.expm1(X['l'][ii].sum())
        a = fuse(ids); b = fuse(rng.permutation(ids)); s = (G['W'][g], G['m'][g], G['C'][g] / G['W'][g], G['f'][g], -torch.expm1(G['l'][g]))
        scale = float(a[2].abs().max())
        for name, x, y, ref in zip(('W', 'mu', 'Sigma', 'f', 'alpha'), s, a, (float(a[0]), math.sqrt(scale), scale, 1 + float(a[3].abs().max()), 1.0)):
            worst[name] = max(worst[name], float((x - y).abs().max()) / ref)
        worst['perm'] = max(worst['perm'], float((a[2] - b[2]).abs().max()) / scale)
    return dict(groups=int(len(pick)), max_relative_error=worst)

def fuse(scene, arm, frac, log=print):
    torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); greedy = clib()
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.dense_ply(scene)); N0 = len(mu); K = int(round(frac * N0))
    S = dict(zip(KEYS, L.prune_by_opacity(mu, sc, q, op, sh, L.NANOGS['opacity_threshold']))); n_leaf = len(S['mu'])
    k = json.load(open(f'{D}/kD.json'))['k_D'] if arm == 'D' else L.NANOGS['k']
    cap = max(1, int(L.NANOGS['merge_cap'] * N0)); G = leaf_stats(S); cur_mu = S['mu']; label = np.arange(n_leaf); rounds, traces = [], {}
    while len(G['W']) > K:
        N = len(G['W']); t = time.time(); E = graph(cur_mu, k); t_knn = time.time() - t
        if 'lam' not in locals(): lam = lam_of(scene, G, E if arm != 'D' else graph(cur_mu, L.NANOGS['k']))
        t = time.time(); P = proposals(G, E, arm, lam); t_prop = time.time() - t
        t = time.time(); acc, info = select(P, N, min(N - K, cap), greedy); del P; t_sel = time.time() - t
        assert len(acc), 'graph exhausted without progress'
        G, keep, size = apply(G, acc)
        assert len(G['W']) == N - int((size - 1).sum())
        new_id = np.full(N, -1); new_id[keep.cpu().numpy()] = np.arange(len(keep))
        for s in range(4):
            m = acc[:, s] >= 0; new_id[acc[m, s]] = len(keep) + np.nonzero(m)[0]
        label = new_id[label]; traces[f'round{len(rounds)}'] = acc
        cur_mu = G['m'].float().cpu().numpy()
        rounds.append(dict(N=N, edges=len(E), by_size=info, t_knn=t_knn, t_proposals=t_prop, t_select=t_sel))
        log(f'{scene} {arm} round {len(rounds) - 1}: N {N} -> {len(G["W"])} ' + ' '.join(f's{s} {v["accepted"]}/{v["candidates"]}' for s, v in info.items())
            + f' knn {t_knn:.0f}s prop {t_prop:.0f}s select {t_sel:.0f}s', flush=True)
    P_ = params(G); d = f'{D}/{scene}/roll_{frac}/{arm}'; os.makedirs(d, exist_ok=True)
    L.store_ply(f'{d}/point_cloud.ply', hdr, P_['mu'], P_['op'], P_['sc'], P_['q'], P_['sh'], app); sec = time.time() - t0
    assert len(P_['mu']) == K and all(np.isfinite(P_[x]).all() for x in KEYS)
    removals = {s: sum(r['by_size'].get(s, {}).get('removals', 0) for r in rounds) for s in (2, 3, 4)}
    assert sum(removals.values()) == n_leaf - K
    # does an accepted size-3/4 group end as its own output primitive, or is it absorbed into a later group?
    n_leaves = np.bincount(label, minlength=K)
    mass = (2 * math.pi) ** 1.5 * P_['op'].astype(np.float64) * P_['sc'].astype(np.float64).prod(1); Wk = G['W'].cpu().numpy()
    r = dict(scene=scene, arm=arm, frac=frac, K=K, k=k, lam=lam, sec=sec, after_prune=n_leaf, removals=removals,
             multiway_share=(removals[3] + removals[4]) / (n_leaf - K), rounds=rounds,
             leaves_per_output={str(v): int(c) for v, c in zip(*np.unique(np.minimum(n_leaves, 9), return_counts=True))},
             implied_over_leaf_mass=float(mass.sum() / Wk.sum()), mass_ratio_quantiles=np.quantile(mass / Wk, [.01, .1, .5, .9, .99]).tolist(),
             alpha_gt_099=float((P_['op'] > 0.99).mean()), peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
             peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, load=os.getloadavg(), sha=L.sha(f'{d}/point_cloud.ply'))
    r['direct_check'] = direct_check(G, S, label, np.random.default_rng(SEED))
    np.savez(f'{d}/trace.npz', label=label, **traces)
    json.dump(r, open(f'{d}/encode.json', 'w'), indent=1)
    log('RESULT', json.dumps({x: r[x] for x in ('scene', 'arm', 'frac', 'K', 'lam', 'sec', 'removals', 'multiway_share', 'implied_over_leaf_mass', 'alpha_gt_099', 'direct_check', 'peak_gpu_gb')}))

def calib():
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.dense_ply('bicycle'))
    S = dict(zip(KEYS, L.prune_by_opacity(mu, sc, q, op, sh, L.NANOGS['opacity_threshold'])))
    G = leaf_stats(S); E = graph(S['mu'], 16); lam = lam_of('bicycle', G, E); P = proposals(G, E, 'C', lam)
    work = {s: len(P[s][0]) for s in P}; target = sum(s * n for s, n in work.items()); del P; res = []
    for k in range(17, 33):
        n = len(graph(S['mu'], k)); res.append(dict(k=k, edges=n, members=2 * n))
        if 2 * n >= target: break
    json.dump(dict(k_D=res[-1]['k'], C_candidates=work, C_members=target, D=res), open(f'{D}/kD.json', 'w'), indent=1)
    print('C candidates', work, 'members', target, '-> k_D', res[-1])

if __name__ == '__main__':
    if sys.argv[1] == 'calib': calib()
    else: fuse(sys.argv[1], sys.argv[2], float(sys.argv[3]))
