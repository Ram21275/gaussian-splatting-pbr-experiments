"""Phase 4: perturbation strategies. Run from the GAINS clone: python perturb.py <scene>"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from sens import *
from utils.refl_utils import get_specular_color_surfel
R4 = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase4"; U = "/media/kavinder/hdd3/RAM/gaussian-splatting/data/unseen_envmaps/"
LIGHTS = ["envmaps/syn4r/envmap6.exr", "envmaps/syn4r/envmap12.exr", "envmaps/high_res_envmaps_2k/sunset_000.hdr", U + "studio_small_08.hdr", U + "kloofendal_48d_partly_cloudy_puresky.hdr", U + "brown_photostudio_02.hdr"]
RADII = [.0125, .025, .05, .1, .2, .4]; NR = 16


def lin(c, cam): return c.new(cam, c.g, c.a, c.bg, srgb=False, opt=c.a, render_seg=False, scene_level=c.a.scene_level)


def shade(env, maps, rn, al, rays):
    """Official deferred shading on a pixel list. maps (B,N,8)=[refl,rough,albedo,dnormal]; rn,al,rays (N,.)."""
    B, N, _ = maps.shape; f = lambda x: x.reshape(1, B * N, -1).contiguous(); ex = lambda x: f(x[None].expand(B, -1, -1))
    refl, rough, alb = f(maps[..., :1]), f(maps[..., 1:2]), f(maps[..., 2:5]); a = ex(al)
    nm = f(rn[None] + maps[..., 5:8]) / a.clamp_min(1e-6)
    sp, _ = get_specular_color_surfel(env, alb, (1, B * N, None), nm, a, refl_strength=refl, roughness=rough, viewpoint_cam=types.SimpleNamespace(rays_d=ex(rays)))
    return (env(nm.contiguous(), mode="diffuse") * alb * (1 - refl) + sp.permute(1, 2, 0)).reshape(B, N, 3)


@torch.no_grad()
def weights(c, cam, ids):
    K = len(ids); out = []; G = len(c.g.get_xyz)
    for a in range(0, K, 8):
        f = torch.zeros(G, 8, device="cuda"); j = torch.arange(a, min(a + 8, K), device="cuda"); f[ids[j], j - a] = 1; out.append(raster_features(c, cam, f)[:len(j)])
    W = torch.cat(out); m = W.sum(0) > 0; return W[:, m].T, m        # (N,K)


def dfeat(c, p, cam, S):
    """Per-Gaussian feature change for parameter rows S (B,7) in Phase 3 units; same clamping as Perturb."""
    ids, fr = p["ids"], p["frame"]; g = c.g; B = len(S); n = P.geo_n[ids]
    dirs = torch.nn.functional.normalize(g.get_xyz[ids] - cam.camera_center, dim=-1); sg = torch.where((n * -dirs).sum(-1, keepdim=True) >= 0, 1., -1.)
    w = UNIT * (S[:, :1] * fr[1] + S[:, 1:2] * fr[2]); ax = torch.linalg.cross(fr[0].expand_as(w), w); z = torch.zeros_like(ax[:, 0])
    Kx = torch.stack([z, -ax[:, 2], ax[:, 1], ax[:, 2], z, -ax[:, 0], -ax[:, 1], ax[:, 0], z], -1).view(B, 3, 3)
    dn = sg[None] * torch.einsum("bij,kj->bki", torch.matrix_exp(Kx) - torch.eye(3, device="cuda"), n)
    r0 = P.rough(g.get_rough)[ids]; add = lambda x, s: (x[None] + UNIT * s[:, None, :]).clamp(0, 1) - x[None]
    dm = add(g.get_refl[ids], S[:, 6:7]), add(r0, S[:, 5:6]), add(g.get_ori_color[ids], S[:, 2:5])
    real = torch.sqrt(w.norm(dim=-1)[:, None] ** 2 + sum((d ** 2).sum(-1) for d in dm)).mean(1) / (UNIT * S.norm(dim=-1)).clamp_min(1e-12)
    return torch.cat([dm[0], dm[1], dm[2], dn], -1), real


def directions(G, rng):
    E = lambda k: np.linalg.eigh(G[np.ix_(k, k)])
    def sub(k): v = np.zeros(7); v[k] = E(k)[1][:, 0]; return v
    N, M = [0, 1], [2, 3, 4, 5, 6]; D = {"P2": np.eye(7)[int(np.argmin(np.diag(G)))], "P3": sub(M), "P4": sub(N), "P5": sub(list(range(7)))}
    # P5j: min |J(a,b)|^2 with |a|^2=|b|^2=1/2 -> scan a, solve the sphere-constrained quadratic for b
    w, V = np.linalg.eigh(G[np.ix_(M, M)]); best = (np.inf, None)
    for t in np.linspace(0, np.pi, 721)[:-1]:
        a = np.array([np.cos(t), np.sin(t)]) / np.sqrt(2); h = V.T @ (G[np.ix_(M, N)] @ a)
        f = lambda mu: ((h / (w + mu)) ** 2).sum() - .5         # b = -(Gmm+mu)^-1 g, mu > -w_min gives the global minimum
        lo, hi = -w[0] + 1e-14, max(1., 10 * np.linalg.norm(h)) ; 
        if f(lo) < 0: b = -h / np.maximum(w - w[0], 1e-14); b[0] = 0; b[0] = np.sqrt(max(.5 - (b ** 2).sum(), 0))
        else:
            for _ in range(200): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
            b = -h / (w + hi)
        v = np.concatenate([a, V @ b]); q = v @ G @ v
        if q < best[0]: best = (q, v)
    D["P5j"] = best[1] / np.linalg.norm(best[1])
    for k in D: D[k] = D[k] * (np.sign(D[k][np.argmax(np.abs(D[k]))]) or 1)
    X = rng.normal(size=(NR, 7)); 
    for i, x in enumerate(X): D[f"P1_{i}"] = x / np.linalg.norm(x)
    return D


def main():
    scene = sys.argv[1]; os.makedirs(R4, exist_ok=True); c = Ctx(scene); fit = c.g.env_map; envs = [fit]
    for l in LIGHTS: c.g.set_envmap(l); envs.append(c.g.env_map)
    c.g.env_map = fit
    ps = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)
    for p in ps: p["ids"] = p["ids"].cuda(); p["frame"] = p["frame"].cuda()
    tc = c.sc.getTestCameras(); held = [tc[round(i * (len(tc) - 1) / 15)] for i in range(16)]; cams = list(c.cams) + held
    res = {"scene": scene, "lights": ["fitted"] + [os.path.basename(l) for l in LIGHTS], "radii": RADII, "rows": []}; chk = 0.
    WW = []
    for p in ps:
        L = []
        for cam in cams: W, m = weights(c, cam, p["ids"]); L.append((W.half().cpu() if False else W.cpu(), m.cpu()))
        WW.append(L)
    for op, ro in [("trained", None), ("r0.3", .3), ("r0.5", .5)]:
        P.rough_override = ro; base = []; Dm = []
        for vi, cam in enumerate(cams):
            with torch.no_grad():
                o = lin(c, cam); base.append((P.keep.clone(), o["rend_normal"], o["rend_alpha"], o["render"]))
            if vi < 8:
                P.E = torch.zeros(8, *o["render"].shape[-2:], device="cuda", requires_grad=True); im = lin(c, cam)["render"]
                Dm.append(torch.stack([torch.autograd.grad(im[k].sum(), P.E, retain_graph=k < 2)[0] for k in range(3)])); P.E = None
        fg = [sum(int((b[2] > .5).sum()) for b in base[:8]), sum(int((b[2] > .5).sum()) for b in base[8:])]
        for pi, p in enumerate(ps):
            J, _ = jac_ad(c, p, Dm); F = torch.cat([j.reshape(-1, 7) for j in J]).double(); G = (F.T @ F / (3 * sum(p["px"]))).cpu().numpy()
            D = directions(G, np.random.default_rng(1000 + pi)); names = list(D)
            S = torch.tensor(np.stack([sg * D[k] * r / UNIT for k in names for sg in (1, -1) for r in RADII]), dtype=torch.float32, device="cuda")
            nl = len(envs); loc = np.zeros((2, nl, len(S))); al_ = np.zeros((2, nl, len(S))); cnt = [0, 0]; b2 = np.zeros((2, nl)); real = None
            with torch.no_grad():
                for vi, cam in enumerate(cams):
                    W, m = WW[pi][vi]; h = int(vi >= 8)
                    if not len(W): continue
                    W, m = W.cuda(), m.cuda(); f0, rn, al, im = base[vi]; q = W.sum(1) > .5; cnt[h] += int(q.sum())
                    f0, rn, al, rays = f0[:, m].T, rn[:, m].T, al[:, m].T, cam.rays_d[m]; dF, real = dfeat(c, p, cam, S)
                    step = max(1, 1500000 // len(W))
                    for li, env in enumerate(envs):
                        z = shade(env, f0[None], rn, al, rays)[0]; b2[h, li] += float(z[q].double().pow(2).sum())
                        for a in range(0, len(S), step):
                            e = (shade(env, f0[None] + torch.einsum("nk,bkf->bnf", W, dF[a:a + step]), rn, al, rays) - z).pow(2).sum(-1)
                            loc[h, li, a:a + step] += e[:, q].double().sum(1).cpu().numpy(); al_[h, li, a:a + step] += e.double().sum(1).cpu().numpy()
                        if pi % 6 == 0 and vi in (int(np.argmax(p["px"])), 12) and li in (0, 1, 4):      # against the full patched renderer
                            c.g.env_map = env; i = 8 * len(RADII) + 4; P.ids, P.frame = p["ids"], p["frame"]
                            for i in (4, 4 * 2 * len(RADII) + 3, 6 * 2 * len(RADII) + 4):
                                P.s = S[i]; full = lin(c, cam)["render"][:, m].T; mine = shade(env, f0[None] + torch.einsum("nk,bkf->bnf", W, dF[i:i + 1]), rn, al, rays)[0]; chk = max(chk, float((full - mine).abs().max()))
                            P.s = P.ids = P.frame = None; c.g.env_map = fit
            sh = (2, nl, len(names), 2, len(RADII)); rms = lambda e, n: np.sqrt(e / max(3 * n, 1)).reshape(sh)
            res["rows"].append(dict(op=op, patch=pi, cls=p["cls"], G=G.tolist(), names=names, dirs=[D[k].tolist() for k in names], local=np.stack([rms(loc, cnt[i])[i] for i in (0, 1)]).round(7).tolist(),
                full=np.stack([rms(al_, fg[i])[i] for i in (0, 1)]).round(8).tolist(), cnt=cnt, base=[[float(np.sqrt(b2[i, l] / max(3 * cnt[i], 1))) for l in range(nl)] for i in (0, 1)], realised=real.reshape(len(names), 2, len(RADII)).cpu().numpy().round(4).tolist()))
        print(scene, op, "done; max abs difference against full renderer so far %.2e" % chk, flush=True)
    res["check"] = chk; json.dump(res, open(f"{R4}/{scene}.json", "w")); print("saved", scene)


if __name__ == "__main__": main()
