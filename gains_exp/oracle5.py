"""Phase 5: relighting-aware directions and correction oracle. Protocol: experiments/PHASE5_PROTOCOL.md

Run from the GAINS clone: run_sens.sh oracle5.py <scene> [--no-align] [--native-orient]
--native-orient: protocol amendment 1, drops the extra 90 degree turn that official set_envmap adds to relighting environments.
"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
import time
from scipy.linalg import eigh
from audit4 import *
from utils.graphics_utils import srgb_to_rgb

OUT5 = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase5"
REF = {"envmap6": LIGHTS[0], "envmap12": LIGHTS[1]}; PROBES = LIGHTS[2:]
FIT_CAMS = [5 + 12 * i for i in range(16)]; TEST_CAMS = [11 + 12 * i for i in range(16)]
RHO, TAU, TAUS = 2.0, .005, (.005, .01, .02)                 # RHO in units of 0.1
LAM = (TAU / RHO) ** 2; NRAND = 16; MINPX = 100
BLOCKS = {"RA-N": [0, 1], "RA-M": [2, 3, 4, 5, 6], "RA-J": list(range(7))}


def reference(cam, light):
    """Linear ground-truth relit image (3,H,W) and its valid mask."""
    d, b = os.path.split(cam.image_path); f = os.path.join(os.path.dirname(d), "test_rli", f"{light}_{b.split('_')[0]}.png")
    x = torch.tensor(np.array(Image.open(f).convert("RGBA")), device="cuda").float() / 255
    return srgb_to_rgb(x[..., :3] * x[..., 3:]).permute(2, 0, 1), x[..., 3] >= 250 / 255


class PixelSet:
    """Masked pixels of one patch, concatenated over a camera set, with fast batched shading.

    maps = baseline maps + W @ (material change) + (view-signed W @ normals) @ (R - I)^T
    """
    def __init__(s, c, p, cams, base, gt=None, keep_views=False):
        g, ids = c.g, p["ids"]; cols = {k: [] for k in ("W", "N", "f0", "rn", "al", "rays")}; s.views = []; s.gt = {}
        s.frame = p["frame"]; s.n_geo = P.geo_n[ids]
        s.mat = torch.cat([g.get_refl[ids], P.rough(g.get_rough)[ids], g.get_ori_color[ids]], 1)      # (K,5)
        refs = {l: [] for l in (gt or {})}
        for vi, cam in enumerate(cams):
            W, m = weights(c, cam, ids)
            if not len(W): continue
            f0, rn, al, _ = base[vi]; q = W.sum(1) > MASK
            if gt: q = q & gt[next(iter(gt))][vi][1][m]
            dirs = torch.nn.functional.normalize(g.get_xyz[ids] - cam.camera_center, dim=-1)
            sg = torch.where((s.n_geo * -dirs).sum(-1, keepdim=True) >= 0, 1., -1.); W = W[q]
            for k, x in (("W", W), ("N", W @ (sg * s.n_geo)), ("f0", f0[:, m].T[q]), ("rn", rn[:, m].T[q]), ("al", al[:, m].T[q]), ("rays", cam.rays_d[m][q])): cols[k].append(x)
            for l in refs: refs[l].append(gt[l][vi][0][:, m].T[q])
            if keep_views: s.views.append((cam, m, q))
        for k, v in cols.items(): setattr(s, k, torch.cat(v) if v else torch.zeros(0, 1, device="cuda"))
        s.n = len(s.W); s.gt = {l: torch.cat(v) for l, v in refs.items() if v}

    def maps(s, S):
        """Feature-map change (B,N,8) for parameter rows S (B,7) in units."""
        B = len(S); order = [6, 5, 2, 3, 4]
        dm = ((s.mat[None] + UNIT * S[:, None, order]).clamp(0, 1) - s.mat[None])                     # (B,K,5)
        w = UNIT * (S[:, :1] * s.frame[1] + S[:, 1:2] * s.frame[2]); ax = torch.linalg.cross(s.frame[0].expand_as(w), w); z = torch.zeros_like(ax[:, 0])
        K = torch.stack([z, -ax[:, 2], ax[:, 1], ax[:, 2], z, -ax[:, 0], -ax[:, 1], ax[:, 0], z], -1).view(B, 3, 3)
        E = torch.matrix_exp(K) - torch.eye(3, device="cuda")
        M = (s.W @ dm.permute(1, 0, 2).reshape(dm.shape[1], -1)).view(s.n, B, 5).permute(1, 0, 2)
        return torch.cat([M, torch.einsum("bij,nj->bni", E, s.N)], -1)

    def render(s, env, S): return shade(env, s.f0[None] + s.maps(S), s.rn, s.al, s.rays)

    @torch.no_grad()
    def loss(s, env, S, target, scale=None):
        """RMS over pixels and channels to target, per row. scale: alignment, then clamp like the references."""
        S = torch.as_tensor(np.atleast_2d(S), dtype=torch.float32, device="cuda"); out = []; step = max(1, 1500000 // s.n)
        for a in range(0, len(S), step):
            z = s.render(env, S[a:a + step])
            if scale is not None: z = (z * scale).clamp(0, 1)
            out.append((z - target).pow(2).double().mean((1, 2)).sqrt())
        return torch.cat(out).cpu().numpy()

    def clipped(s, v):
        """Share of patch Gaussians with a material value stopped at 0 or 1 by the correction v."""
        x = s.mat + UNIT * torch.as_tensor(np.asarray(v)[[6, 5, 2, 3, 4]], dtype=torch.float32, device="cuda")
        return float((((x < 0) | (x > 1)) & (torch.as_tensor(np.abs(np.asarray(v)[[6, 5, 2, 3, 4]]) > 1e-6, device="cuda"))).any(1).float().mean())


def top_generalised(A, B, idx, k=2):
    w, V = eigh(A[np.ix_(idx, idx)], B[np.ix_(idx, idx)]); X = np.zeros((7, k)); X[idx] = V[:, ::-1][:, :k]
    return X / np.linalg.norm(X, axis=0), w[::-1][:k]


def subspaces(A, G, rng):
    """Method -> list of 7x2 bases (first column used for k=1). Columns unit length."""
    B = G + LAM * np.eye(7); wB, VB = np.linalg.eigh(B); wA, VA = np.linalg.eigh(A); D = {"CAP": [VB[:, :2]], "PROBE": [VA[:, ::-1][:, :2]]}; q = {}
    for m, idx in BLOCKS.items(): X, q[m] = top_generalised(A, B, idx); D[m] = [X]
    D["RAND"] = [x / np.linalg.norm(x, axis=0) for x in rng.normal(size=(NRAND, 7, 2))]
    return D, q


class Fitter:
    """Constrained coefficient search. Capture RMS is always measured on the nonlinear render."""
    def __init__(s, cap, fit, envs, scales): s.cap, s.fit, s.envs, s.scales = cap, fit, envs, scales; s.z0 = cap.render(envs["fitted"], torch.zeros(1, 7, device="cuda"))[0].detach()

    def cost(s, S, light): return s.fit.loss(s.envs[light], S, s.fit.gt[light], s.scales[light])
    def capture(s, S): return s.cap.loss(s.envs["fitted"], S, s.z0)

    def grid(s, k, X, coarse, tau, light):
        """coarse: (C, capture, cost) shared between folds and tolerances; then two refinement rounds."""
        C, cap, cost = coarse; h = RHO / 32 if k == 1 else RHO / 12; n = 16 if k == 1 else 6
        best = min(((cost[i], *C[i]) for i in np.nonzero(cap <= tau)[0]), key=lambda t: t[0]); c0, f0 = np.array(best[1:]), best[0]
        off = np.linspace(-1, 1, 2 * n + 1); off = off[:, None] if k == 1 else np.stack(np.meshgrid(off, off), -1).reshape(-1, 2)
        for _ in range(2):
            Q = c0 + h * off; Q = Q[np.linalg.norm(Q @ X.T, axis=1) <= RHO + 1e-9]
            if len(Q):
                S = Q @ X.T; ok = s.capture(S) <= tau
                if ok.any():
                    Q = Q[ok]; f = s.cost(Q @ X.T, light); i = f.argmin()
                    if f[i] < f0: f0, c0 = f[i], Q[i]
            h /= n
        return X @ c0

    def coarse(s, k, X):
        t = np.linspace(-RHO, RHO, 65 if k == 1 else 25); C = t[:, None] if k == 1 else np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
        if k == 2:                                           # the disk is in parameter space, not coefficient space: scale rows to fit
            L = np.linalg.cholesky(X.T @ X + 1e-12 * np.eye(2)); C = C[np.linalg.norm(C, axis=1) <= RHO + 1e-9] @ np.linalg.inv(L)
        C = np.concatenate([np.zeros((1, k)), C]); S = C @ X.T; return C, s.capture(S), {l: s.cost(S, l) for l in REF}

    def cem(s, start, tau, light, rng, rounds=15, pop=512, elite=48):
        """Seven-coordinate search from the best restricted solution. tau=None drops the capture tolerance."""
        best = np.array(start); f0 = s.cost(best, light)[0]; mu, sd = best.copy(), np.full(7, RHO / 2)
        for _ in range(rounds):
            S = mu + sd * rng.normal(size=(pop, 7)); S[: pop // 4] = best + .25 * sd * rng.normal(size=(pop // 4, 7))
            S *= np.minimum(1, RHO / np.linalg.norm(S, axis=1))[:, None]
            f = s.cost(S, light)
            if tau is not None: f = np.where(s.capture(S) <= tau, f, np.inf)
            i = np.argsort(f)[:elite]; i = i[np.isfinite(f[i])]
            if not len(i): sd *= .5; mu = best.copy(); continue
            if f[i[0]] < f0: f0, best = f[i[0]], S[i[0]].copy()
            E = np.vstack([S[i], best]); mu = .3 * mu + .7 * E.mean(0); sd = .3 * sd + .7 * E.std(0) + 1e-4
        return best


@torch.no_grad()
def baselines(c, cams):
    out = []
    for cam in cams: o = lin(c, cam); out.append((P.keep.clone(), o["rend_normal"], o["rend_alpha"], o["render"]))
    return out


@torch.no_grad()
def alignment(c, cams, gt, env):
    """Official scale: per-channel median of reference / unchanged baseline over reference foreground pixels."""
    old = c.g.env_map; c.g.env_map = env; r = []
    for cam, (y, m) in zip(cams, gt): r.append((y / lin(c, cam)["render"].clamp_min(1e-6))[:, m])
    c.g.env_map = old; return torch.cat(r, 1).median(1).values


def main():
    scene = sys.argv[1]; align = "--no-align" not in sys.argv; native = "--native-orient" in sys.argv; tag = scene + ("_native" if native else "") + ("" if align else "_noalign"); os.makedirs(OUT5, exist_ok=True); t0 = time.time()
    c = Ctx(scene); envs = {"fitted": c.g.env_map}
    for l in list(REF.values()) + PROBES: c.g.set_envmap(l); envs[os.path.basename(l).split(".")[0]] = c.g.env_map
    if native:
        for e in envs.values(): e.set_transform(envs["fitted"].transform)
    c.g.env_map = envs["fitted"]; probes = [os.path.basename(l).split(".")[0] for l in PROBES]; P.rough_override = None
    tc = c.sc.getTestCameras(); sets = {"fit": [tc[i] for i in FIT_CAMS], "test": [tc[i] for i in TEST_CAMS]}
    for i, cam in zip(FIT_CAMS + TEST_CAMS, sets["fit"] + sets["test"]): assert os.path.basename(cam.image_path).startswith(f"{i:03d}_"), cam.image_path
    base = {"cap": baselines(c, c.cams), **{k: baselines(c, v) for k, v in sets.items()}}
    gt = {k: {l: [reference(cam, l) for cam in v] for l in REF} for k, v in sets.items()}
    scales = {k: {l: alignment(c, v, gt[k][l], envs[l]) if align else torch.ones(3, device="cuda") for l in REF} for k, v in sets.items()}
    photos = {"photo": [(srgb_to_rgb(cam.original_image.cuda()), torch.ones_like(cam.original_image[0], dtype=torch.bool).cuda()) for cam in c.cams]}
    ps = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)
    res = dict(scene=scene, align=align, native_orient=native, lam=LAM, rho=RHO, taus=TAUS, scales={k: {l: x.tolist() for l, x in v.items()} for k, v in scales.items()}, patches=[], rows=[])
    for pi, p in enumerate(ps):
        p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda(); rng = np.random.default_rng(2000 + pi)
        with torch.no_grad(): cap = PixelSet(c, p, c.cams, base["cap"], photos); fit, test = (PixelSet(c, p, sets[k], base[k], gt[k]) for k in ("fit", "test"))
        info = dict(patch=pi, cls=p["cls"], n_cap=cap.n, n_fit=fit.n, n_test=test.n, excluded=min(fit.n, test.n) < MINPX)
        if info["excluded"]: res["patches"].append(info); print(scene, pi, "excluded", fit.n, test.n); continue
        pv = PatchViews(c, p, c.cams, base["cap"]); G = pv.gram(envs["fitted"], True); A = np.mean([pv.gram(envs[l], True) for l in probes], 0)
        D, q = subspaces(A, G, rng); F = Fitter(cap, fit, envs, scales["fit"]); Z = np.zeros(7)
        score = lambda S: {f"{k}_{l}": s.loss(envs[l], S, s.gt[l], scales[k][l]) for k, s in (("fit", fit), ("test", test)) for l in REF}
        z = score(Z); info.update(A=A.tolist(), G=G.tolist(), q={k: v.tolist() for k, v in q.items()}, dirs={m: X[0].tolist() for m, X in D.items() if m != "RAND"},
                                  base={k: float(v[0]) for k, v in z.items()}, photo_base=float(cap.loss(envs["fitted"], Z, cap.gt["photo"])[0]), state=cap.mat.median(0).values.tolist())
        # linear prediction against the real render, both signs
        zp = {l: cap.render(envs[l], torch.zeros(1, 7, device="cuda"))[0].detach() for l in ["fitted"] + probes}; chk = []
        for m in ("CAP", "PROBE", "RA-N", "RA-M", "RA-J"):
            for sg in (1, -1):
                for r in (.001, .0125, .05, .2):
                    v = sg * D[m][0][:, 0] * r / UNIT; chk.append([m, sg, r, float(np.sqrt(v @ G @ v)), float(cap.loss(envs["fitted"], v, zp["fitted"])[0]), float(np.sqrt(v @ A @ v)), float(np.sqrt(np.mean([cap.loss(envs[l], v, zp[l])[0] ** 2 for l in probes])))])
        info["deriv"] = chk; res["patches"].append(info); sol = {}
        for m, Xs in D.items():
            for j, X in enumerate(Xs):
                for k in (1, 2):
                    C, cp, co = F.coarse(k, X[:, :k])
                    for tau in TAUS:
                        for l in REF: sol[m, j, k, tau, l] = F.grid(k, X[:, :k], (C, cp, co[l]), tau, l)
        for l in REF:
            for tau in TAUS:
                cand = np.array([Z] + [v for key, v in sol.items() if key[3] == tau and key[4] == l]); sol["ORACLE7", 0, 7, tau, l] = F.cem(cand[F.cost(cand, l).argmin()], tau, l, rng)
            cand = np.array([v for key, v in sol.items() if key[4] == l]); sol["ORACLE7-free", 0, 7, 0., l] = F.cem(cand[F.cost(cand, l).argmin()], None, l, rng)
        keys = list(sol); S = np.array([sol[k] for k in keys]); sc = score(S); ca = F.capture(S); ph = cap.loss(envs["fitted"], S, cap.gt["photo"])
        for i, (m, j, k, tau, l) in enumerate(keys):
            o = "envmap12" if l == "envmap6" else "envmap6"
            res["rows"].append(dict(patch=pi, cls=p["cls"], method=m, draw=j, k=k, tau=tau, fit_light=l, test_light=o, v=np.round(S[i], 5).tolist(), step=float(np.linalg.norm(S[i])) * UNIT, capture_change=float(ca[i]), photo_rms=float(ph[i]), clipped=cap.clipped(S[i]),
                fit_obj=float(sc[f"fit_{l}"][i]), same_light=float(sc[f"test_{l}"][i]), test=float(sc[f"test_{o}"][i]), base_fit=info["base"][f"fit_{l}"], base_same=info["base"][f"test_{l}"], base_test=info["base"][f"test_{o}"], photo_base=info["photo_base"]))
        if pi == 0:                                          # fast shading against the full patched renderer, at a fitted correction
            with torch.no_grad():
                v = torch.tensor(sol["ORACLE7", 0, 7, TAU, "envmap6"], dtype=torch.float32, device="cuda"); cam = sets["test"][0]; one = PixelSet(c, p, [cam], base["test"][:1], {"envmap6": gt["test"]["envmap6"][:1]}, True)
                if one.n: c.g.env_map = envs["envmap6"]; P.ids, P.frame, P.s = p["ids"], p["frame"], v; full = lin(c, cam)["render"][:, one.views[0][1]].T[one.views[0][2]]; P.ids = P.s = P.frame = None; c.g.env_map = envs["fitted"]; res["renderer_check"] = float((full - one.render(envs["envmap6"], v[None])[0]).abs().max()); print("renderer check %.1e" % res["renderer_check"])
        json.dump(res, open(f"{OUT5}/{tag}.json", "w")); print(scene, pi, p["cls"], f"n={cap.n}/{fit.n}/{test.n}", f"{time.time()-t0:.0f}s", flush=True)
    print("saved", tag)


if __name__ == "__main__": main()
