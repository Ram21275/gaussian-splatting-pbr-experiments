"""diag.py <scene> checks|smoke|run|report  -- adaptive-merge diagnostic (protocol.md).
checks: synthetic numerical checks of the probe (no data).  smoke: training-only numerical smoke test on a few candidates (seed 7,
no accuracy computed).  run: the frozen diagnostic (seed 20261216).  report: accuracies, paired differences, rule outcome."""
import sys, os, json, math, time, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L, probe as PB
SEED, SMOKE_SEED = 20261216, 7
N_GROUPS, N_REF, NCELL, NCAM, BOOT = 200, 2000, 4, 4, 2000
ROUNDS = {'early': 0, 'middle': 1, 'late': 2}            # bicycle has exactly 3 NanoGS rounds (repro_official.json)
def dump(p, d): json.dump(d, open(p, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# ---------------------------------------------------------------- round analysis
def analyse(S):
    """official order, bins, selected edges and live competitors.
    A live competitor of a selected edge s = (x, y) is an unselected edge f = (x, k) in the same bin with k unused at the moment s was
    accepted (k never used this round, or used later in the order): demoting s inside its bin could let f be selected instead."""
    E = np.asarray(S['edges']).astype(np.int64); w = np.asarray(S['w']); pairs = np.asarray(S['pairs']).astype(np.int64); N = S['mu'].shape[0]
    fin = np.nonzero(np.isfinite(w))[0]; order = fin[np.argsort(w[fin], kind='mergesort')]
    pos = np.full(len(E), np.iinfo(np.int64).max); pos[order] = np.arange(len(order))
    key = E[:, 0] * N + E[:, 1]; assert (np.diff(key) > 0).all()
    sel = np.searchsorted(key, pairs[:, 0] * N + pairs[:, 1]); assert (key[sel] == pairs[:, 0] * N + pairs[:, 1]).all()
    sel_of = np.full(N, -1); sel_of[pairs[:, 0]] = sel; sel_of[pairs[:, 1]] = sel
    used = np.full(N, np.iinfo(np.int64).max); used[pairs[:, 0]] = pos[sel]; used[pairs[:, 1]] = pos[sel]
    b = L.cost_bins(w); is_sel = np.zeros(len(E), bool); is_sel[sel] = True
    comp = []                                                     # (selected edge, competitor edge, shared node)
    for side in (0, 1):
        x = E[:, side]; k = E[:, 1 - side]; s = sel_of[x]
        ok = (~is_sel) & np.isfinite(w) & (s >= 0)
        ok[ok] &= (b[s[ok]] == b[ok]) & (used[k[ok]] > pos[s[ok]])
        f = np.nonzero(ok)[0]; comp.append(np.stack([s[f], f, x[f]], 1))
    comp = np.concatenate(comp); comp = comp[np.lexsort((comp[:, 1], comp[:, 0]))]
    return dict(E=E, w=w, b=b, comp=comp, n_sel=len(sel), fin=fin)

def cells_of(mu, box):
    lo, hi = box; c = np.clip(((mu - lo) / (hi - lo) * NCELL).astype(int), 0, NCELL - 1); return c[:, 0] * NCELL * NCELL + c[:, 1] * NCELL + c[:, 2]

def sample(A, S, rng, n, box):
    """one competitor per selected edge (uniform), then round-robin over spatial cells in random order"""
    comp = A['comp']; g, start = np.unique(comp[:, 0], return_index=True); cnt = np.diff(np.append(start, len(comp)))
    pick = comp[start + (rng.random(len(g)) * cnt).astype(int)]
    cell = cells_of(np.asarray(S['mu'])[pick[:, 2]], box); by = {}
    for t, c in zip(pick, cell): by.setdefault(int(c), []).append(t)
    for c in by: rng.shuffle(by[c])
    order = list(by); rng.shuffle(order); out = []
    while len(out) < min(n, len(pick)):
        for c in order:
            if by[c] and len(out) < n: out.append((by[c].pop(), c))
    return out, dict(groups=int(len(g)), comparisons_available=int(len(comp)))

# ---------------------------------------------------------------- rendering (official rasterizer, full images)
class Rend:
    def __init__(self, scene):
        sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
        self.s1 = s1_cpu_images(); a, g, sc = self.s1.load_scene(scene); self.cams = sc.getTrainCameras(); del g; torch.cuda.empty_cache()
        from gaussian_renderer import GaussianRasterizationSettings, GaussianRasterizer; self.GRS, self.GR = GaussianRasterizationSettings, GaussianRasterizer
        self.C = torch.stack([c.camera_center for c in self.cams]).cpu().numpy()
    def load(self, S):
        """GPU buffer with one spare slot (opacity 0) for the replacement; snapshot kept on host for restores"""
        n = S['mu'].shape[0]; t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device='cuda')
        z = lambda a, s: np.concatenate([np.asarray(a), np.zeros((1,) + a.shape[1:], np.float32) + s])
        q = np.asarray(S['q']); q = q / np.linalg.norm(q, axis=1, keepdims=True)
        sh = np.asarray(S['sh']); shs = np.concatenate([sh[:, :3, None], sh[:, 3:].reshape(n, 3, 15)], 2).transpose(0, 2, 1)
        self.b = dict(mu=t(z(S['mu'], 0)), sc=t(z(S['sc'], 1e-6)), q=t(z(q.astype(np.float32), np.array([1, 0, 0, 0], np.float32))),
                      op=t(z(np.clip(np.asarray(S['op']), 0, 1)[:, None], 0)), shs=t(np.concatenate([shs, np.zeros((1, 16, 3), np.float32)])))
        self.n = n; self.saved = {k: v.clone() for k, v in self.b.items()}
    def render(self, ci):
        c = self.cams[ci]; b = self.b
        rs = self.GRS(image_height=int(c.image_height), image_width=int(c.image_width), tanfovx=math.tan(c.FoVx * 0.5), tanfovy=math.tan(c.FoVy * 0.5),
                      bg=torch.zeros(3, device='cuda'), scale_modifier=1.0, viewmatrix=c.world_view_transform, projmatrix=c.full_proj_transform,
                      sh_degree=3, campos=c.camera_center, prefiltered=False, debug=False, antialiasing=False)
        with torch.no_grad():
            img, _, _ = self.GR(raster_settings=rs)(means3D=b['mu'], means2D=torch.zeros_like(b['mu']), shs=b['shs'], colors_precomp=None,
                                                     opacities=b['op'], scales=b['sc'], rotations=b['q'], cov3D_precomp=None)
        return img.clamp(0, 1)
    def intervene(self, i, j, m):
        """G_e: zero the opacity of i and j (removes them from every pixel: alpha < 1/255 is skipped) and fill the spare slot with m_e"""
        b = self.b; b['op'][[i, j]] = 0; n = self.n
        b['mu'][n] = torch.as_tensor(m['mu'][0], device='cuda'); b['sc'][n] = torch.as_tensor(m['sc'][0], device='cuda')
        q = np.asarray(m['q'][0], np.float32); b['q'][n] = torch.as_tensor(q / np.linalg.norm(q), device='cuda')
        b['op'][n] = float(np.clip(m['op'][0], 0, 1)); sh = np.asarray(m['sh'][0])
        b['shs'][n] = torch.as_tensor(np.concatenate([sh[:3, None], sh[3:].reshape(3, 15)], 1).T.copy(), device='cuda')
    def restore(self):
        for k in self.b: self.b[k].copy_(self.saved[k])
    def cams_for(self, p):
        """NCAM nearest training cameras whose frustum contains point p (view depth > 0.2, inside the image)"""
        ph = torch.tensor([*p, 1.0], device='cuda', dtype=torch.float32); ok = []
        for ci in np.argsort(np.linalg.norm(self.C - p, axis=1), kind='stable'):
            c = self.cams[ci]; v = ph @ c.world_view_transform; x = ph @ c.full_proj_transform; x = x[:3] / x[3]
            if float(v[2]) > 0.2 and abs(float(x[0])) <= 1 and abs(float(x[1])) <= 1: ok.append(int(ci))
            if len(ok) == NCAM: break
        return ok

def gimg(I): return torch.cat([(I[:, 1:] - I[:, :-1]).reshape(-1), (I[:, :, 1:] - I[:, :, :-1]).reshape(-1)])
def damage(R, cams, base, i, j, m):
    """D (full-image RGB L1 / 3HW, mean over cameras) and gradient-image damage; snapshot restored afterwards"""
    R.intervene(i, j, m); D, Dg = [], []
    for ci in cams:
        I = R.render(ci); I0 = base[ci]
        D.append(float((I - I0).abs().sum()) / I0.numel()); Dg.append(float((gimg(I) - gimg(I0)).abs().mean()))
    R.restore(); return float(np.mean(D)), float(np.mean(Dg))

def pair_sets(S, i, j, m, dev='cuda'):
    return PB.tens(S, np.array([i, j])), {k: torch.as_tensor(np.asarray(m[k]).astype(np.float64).reshape(1, -1) if k != 'op' else
                                                           np.asarray(m[k]).astype(np.float64).reshape(1), device=dev) for k in L.KEYS}

def probe_terms(S, i, j, G=PB.GRID):
    m = L.merged(S, i, j); Pb, Pa = pair_sets(S, i, j, m); t = time.time(); r = PB.terms(Pb, Pa, G); torch.cuda.synchronize()
    return r, time.time() - t, m

# ---------------------------------------------------------------- synthetic checks
def checks():
    from utils.sh_utils import eval_sh
    dev = 'cuda'; out = {}; T = lambda **k: {n: torch.tensor(v, dtype=torch.float64, device=dev) for n, v in k.items()}
    rng = np.random.default_rng(0); sh = torch.tensor(rng.normal(size=(5, 48)) * 0.3, device=dev)
    d = (0., 0., -1.); s16 = torch.cat([sh[:, :3, None], sh[:, 3:].reshape(5, 3, 15)], 2)
    ref = (eval_sh(3, s16, torch.tensor([d] * 5, dtype=torch.float64, device=dev)) + 0.5).clamp_min(0)
    out['sh_matches_official_eval_sh'] = float((PB.sh_color(sh, d) - ref).abs().max())
    dc = lambda rgb: [(c - 0.5) / PB.C0 for c in rgb] + [0.0] * 45
    # two-layer hand pixel: both isotropic at xy = 0, splat 1 in front (smaller z) along +z
    P2 = T(mu=[[0, 0, 0.0], [0, 0, 1.0]], sc=[[0.1] * 3, [0.2] * 3], q=[[1, 0, 0, 0]] * 2, op=[0.5, 0.6], sh=[dc([0.9, 0.2, 0.1]), dc([0.1, 0.3, 0.8])])
    c, h = PB.grid_for(P2, P2, 0, 1, PB.GRID); a_img, C_img = PB.image(P2, (0, 0, 1), 0, 1, c, h, PB.GRID)
    px = 2 * h / PB.GRID; u = -h + 5.5 * px; v = -h + 9.5 * px; r2 = (u + float(c[0])) ** 2 + (v + float(c[1])) ** 2
    a1 = min(0.99, 0.5 * math.exp(-0.5 * r2 / (0.01 + 0.3 * px * px))); a2 = min(0.99, 0.6 * math.exp(-0.5 * r2 / (0.04 + 0.3 * px * px)))
    a_h = a1 + (1 - a1) * a2; C_h = [a1 * x + (1 - a1) * a2 * y for x, y in zip([0.9, 0.2, 0.1], [0.1, 0.3, 0.8])]
    out['hand_pixel'] = dict(alpha=[a_h, float(a_img[5, 9])], C=[C_h, C_img[5, 9].tolist()],
                             max_err=max(abs(a_h - float(a_img[5, 9])), *[abs(x - float(y)) for x, y in zip(C_h, C_img[5, 9])]))
    # identical before/after
    out['identical_C'] = float(PB.C_score(PB.terms(P2, P2, same=True), np.ones(4))); out['identical_C_same_set'] = float(PB.C_score(PB.terms(P2, P2), np.ones(4)))
    from nanogs.utils.merge import moment_matching
    def mm(P):
        a = [P[k][[0]].cpu().numpy() for k in L.KEYS]; b = [P[k][[1]].cpu().numpy() for k in L.KEYS]
        r = moment_matching(*a, *b); return {k: torch.as_tensor(np.asarray(x, np.float64), device=dev) for k, x in zip(L.KEYS, r)}
    # dark pair with an empty gap (colour 0), 6 sigma apart along x
    Pd = T(mu=[[-0.3, 0, 0], [0.3, 0, 0]], sc=[[0.05] * 3] * 2, q=[[1, 0, 0, 0]] * 2, op=[0.8, 0.8], sh=[dc([0, 0, 0])] * 2)
    td = PB.terms(Pd, mm(Pd)); out['dark_gap_terms'] = dict(cA=td[0], cC=td[1])
    # colour boundary: red | green, 1 sigma apart, opacity 0.9
    Pc = T(mu=[[-0.025, 0, 0], [0.025, 0, 0]], sc=[[0.05] * 3] * 2, q=[[1, 0, 0, 0]] * 2, op=[0.9, 0.9], sh=[dc([1, 0, 0]), dc([0, 1, 0])])
    Pc_after = dict(Pc, sh=torch.tensor([dc([0.5, 0.5, 0])] * 2, dtype=torch.float64, device=dev))   # same splats, boundary recoloured away
    tc = PB.terms(Pc, Pc_after); out['colour_boundary_terms'] = dict(cA=tc[0], cC=tc[1])
    tm = PB.terms(Pc, mm(Pc)); out['colour_boundary_official_merge_info'] = dict(cA=tm[0], cC=tm[1])
    # same geometry, same colour: no boundary to lose
    Pg = T(mu=Pc['mu'].tolist(), sc=Pc['sc'].tolist(), q=Pc['q'].tolist(), op=[0.9, 0.9], sh=[dc([1, 0, 0])] * 2)
    tg = PB.terms(Pg, mm(Pg)); out['uniform_colour_official_merge_info'] = dict(cA=tg[0], cC=tg[1])
    out['pass'] = dict(sh=out['sh_matches_official_eval_sh'] < 1e-12, hand=out['hand_pixel']['max_err'] < 1e-12,
                       identical=out['identical_C'] == 0 and out['identical_C_same_set'] == 0,
                       dark_gap=td[0] > 0 and td[1] == 0, colour_boundary=tc[0] == 0 and tc[1] > 0)
    return out

# ---------------------------------------------------------------- smoke / run
def collect(scene, seed, n_groups, n_ref, smoke):
    R = Rend(scene); res = dict(rounds={}, seed=seed); rng = np.random.default_rng(seed)
    S0 = L.load_round(scene, 0); mu0 = np.asarray(S0['mu']); box = (np.percentile(mu0, 1, 0), np.percentile(mu0, 99, 0))
    from scipy.stats import spearmanr  # noqa (used in report)
    for name, r in ROUNDS.items():
        S = L.load_round(scene, r); A = analyse(S); smp, info = sample(A, S, rng, n_groups, box)
        info.update(selected=int(A['n_sel']), finite_edges=int(len(A['fin'])), edges_per_bin=float(len(A['fin']) * L.BIN_H))
        R.load(S); rows = []; base = {}
        ref_e = rng.choice(A['fin'], n_ref, replace=False); ref = []
        for e in ref_e:
            i, j = map(int, A['E'][e]); t, sec, _ = probe_terms(S, i, j); ref.append(t.tolist() + [sec])
        ref = np.array(ref); norm = np.median(ref[:, :4], 0) if len(ref) else np.ones(4)
        for (s, f, x), cell in smp:
            p = np.asarray(S['mu'][x], np.float64); cams = R.cams_for(p)
            if not cams: rows.append(dict(sel=int(s), comp=int(f), cell=cell, cams=[])); continue
            for ci in cams:
                if ci not in base: base[ci] = R.render(ci)
            row = dict(sel=int(s), comp=int(f), shared=int(x), cell=cell, cams=cams)
            for tag, e in (('e', s), ('f', f)):
                i, j = map(int, A['E'][e]); t, sec, m = probe_terms(S, i, j); D, Dg = damage(R, cams, base, i, j, m)
                row[tag] = dict(edge=[i, j], cost=float(A['w'][e]), bin=int(A['b'][e]), terms=t.tolist(), probe_sec=sec, D=D, Dg=Dg)
            rows.append(row)
            if len(base) > 60: base.clear()
        res['rounds'][name] = dict(round=r, info=info, norm=norm.tolist(), ref_terms=ref.tolist(), rows=rows,
                                   floor=float(np.mean([1 / (255 * 3 * int(c.image_height) * int(c.image_width)) for c in R.cams])))
        print(name, info, 'norm', norm, flush=True)
        if smoke: res['rounds'][name]['extra'] = smoke_extra(R, S, A, rows, base)
    return res

def smoke_extra(R, S, A, rows, base):
    """numerical checks on real candidates: buffer vs explicit G_e render, restore exactness, swap-order invariance, 32x32 terms"""
    out = []
    for row in rows[:2]:
        if not row['cams']: continue
        i, j = row['e']['edge']; m = L.merged(S, i, j); ci = row['cams'][0]
        Ge = L.apply_one(S, i, j); saved = R.b; n_saved = R.n; R.load(Ge); I_exp = R.render(ci); R.load(S)
        R.intervene(i, j, m); I_buf = R.render(ci); R.restore(); I_back = R.render(ci)
        num_exp = float((I_exp - base[ci]).abs().sum()); num_buf = float((I_buf - base[ci]).abs().sum())
        Pb, Pa = pair_sets(S, i, j, m); Pswap = {k: v.flip(0) for k, v in Pb.items()}
        t1 = PB.terms(Pb, Pa); t2 = PB.terms(Pswap, Pa); t32 = PB.terms(Pb, Pa, 32)
        out.append(dict(numerator_explicit=num_exp, numerator_buffer=num_buf, max_pix_diff_explicit_vs_buffer=float((I_exp - I_buf).abs().max()),
                        restore_exact=bool(torch.equal(I_back, base[ci])), swap_max_diff=float(np.abs(t1 - t2).max()), terms16=t1.tolist(), terms32=t32.tolist()))
    return out

def run(scene, mode):
    D = f'{L.AMP}/{scene}'
    if mode == 'checks':
        c = checks(); dump(f'{D}/checks.json', c); print(json.dumps(c, indent=1, default=lambda o: o.item())); return
    smoke = mode == 'smoke'
    res = collect(scene, SMOKE_SEED if smoke else SEED, 3 if smoke else N_GROUPS, 20 if smoke else N_REF, smoke)
    dump(f'{D}/{"smoke" if smoke else "diag"}.json', res)
    if not smoke: stability(scene, res); dump(f'{D}/diag.json', res)

def stability(scene, res):
    """fixed sample: the first 40 sampled comparisons of the early round, C terms recomputed at 32 x 32"""
    S = L.load_round(scene, 0); rows = [r for r in res['rounds']['early']['rows'] if r['cams']][:40]
    for r in rows:
        for tag in ('e', 'f'):
            i, j = r[tag]['edge']; m = L.merged(S, i, j); Pb, Pa = pair_sets(S, i, j, m); r[tag]['terms32'] = PB.terms(Pb, Pa, 32).tolist()

if __name__ == '__main__': run(sys.argv[1], sys.argv[2])
