"""Phase 6 Part A: swap GAINS factors for reference ones at the score cameras. Run from the GAINS clone:
run_sens.sh decomp6.py <scene> [pixels per camera]"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from diag5 import *
import mc6
from mc6 import Mesh, Env, Bake, integrate, read_env, Surfels, OUT6, RAW, SCORE, Cam


def load_geometry(scene, tag=""):
    mesh = Mesh(f"{OUT6}/{scene}{tag}_mesh.ply"); g = Surfels.__new__(Surfels); g.p = {k: v.cuda() for k, v in torch.load(f"{OUT6}/{scene}{tag}_surfels.pt", weights_only=True).items()}
    t = json.load(open(f"{RAW}/{scene}/transforms_test.json")); cams = {int(os.path.basename(f["file_path"])): Cam(f["transform_matrix"], t["camera_angle_x"]) for f in t["frames"]}
    return mesh, g, cams


@torch.no_grad()
def surface(mesh, g, cam, m):
    """Mesh point, view direction, blended surfel normal, mesh normal for mask pixels; ok = the mesh is hit."""
    o = g.render(cam, 0); r = torch.nn.functional.normalize(cam.rays[m], dim=-1); t, ok, vi, w = mesh.hit(cam.c.expand_as(r), r); N = torch.nn.functional.normalize; x = cam.c + torch.nan_to_num(t, 0, 0, 0)[:, None] * r
    nm = N((mesh.n[vi] * w[..., None]).sum(-2), dim=-1); nm = nm * torch.where((nm * -r).sum(-1, keepdim=True) >= 0, 1., -1.); ns = N(o["n"][m], dim=-1); ns = ns * torch.where((ns * -r).sum(-1, keepdim=True) >= 0, 1., -1.); return x, -r, ns, nm, ok


@torch.no_grad()
def furnace(mesh, eps):
    """Integrator checks: constant light, no occlusion. Diffuse white must return 1; GGX must stay at or below 1."""
    n = torch.nn.functional.normalize(torch.randn(2000, 3, device="cuda"), dim=-1); v = torch.nn.functional.normalize(n + .7 * torch.randn_like(n), dim=-1); v = v * torch.sign((v * n).sum(-1, keepdim=True)); e = {"w": Env(np.ones((64, 128, 3), np.float32))}; one = torch.ones(2000, 1, device="cuda"); z = {"w": torch.zeros_like(mesh.v)}
    f = lambda alb, r, m, f0: float(integrate(mesh, n * 50, v, {"a": n}, {"m": (one.expand(-1, 3) * alb, one * r, one * m)}, list(e.values()), e, z, eps, n, f0=f0)["a", "m", "w", 0].mean())
    return dict(diffuse=f(1., .5, 0., 0.), mirror_r03=f(1., .3, 1., 1.), mirror_r1=f(1., 1., 1., 1.))


def main():
    scene = sys.argv[1]; npx = int(sys.argv[2]) if len(sys.argv) > 2 else 4000; torch.manual_seed(0); t0 = time.time(); c = Ctx(scene); P.rough_override = None; tc = c.sc.getTestCameras(); cams = [tc[i] for i in SCORE]; T0 = c.g.env_map.transform.clone(); fitted = c.g.env_map
    off = {}; lin_e = {}
    for l, p in REF.items(): c.g.set_envmap(p); off[l] = c.g.env_map; off[l].set_transform(T0); lin_e[l] = linear_env(p, off[l])
    c.g.env_map = fitted; base = baselines(c, cams); G = gt_maps(cams, base); mesh, g, all6 = load_geometry(scene)
    raw = {l: read_env(p) for l, p in REF.items()}; envs = {(l, k): Env(raw[l], k) for l in REF for k in ("official", "linear")}; chk = {}
    d = torch.nn.functional.normalize(torch.randn(20000, 3, device="cuda"), dim=-1)
    for l in REF: a, b = envs[l, "linear"](d), lin_e[l](d, mode="pure_env"); q = envs[l, "official"](d); r = off[l](d, mode="pure_env"); chk[f"env_{l}"] = [float(np.corrcoef(a.cpu().flatten(), b.cpu().flatten())[0, 1]), float(np.corrcoef(q.cpu().flatten(), r.cpu().flatten())[0, 1])]
    nontest = [(i, cam) for i, cam in all6.items() if i not in SCORE][::4]; bake = Bake(mesh, scene, g, nontest); eps = bake.eps; chk["furnace"] = furnace(mesh, eps); chk["albedo_seen"] = bake.seen; baked = bake.run(envs); print(scene, "checks", chk, f"{time.time()-t0:.0f}s", flush=True)
    acc = {}; ref = {l: [] for l in REF}; stat = []; cid = []
    for ci, (i, cam, (f0, rn, al, _), gm) in enumerate(zip(SCORE, cams, base, G)):
        c6 = all6[i]; assert (c6.c - cam.camera_center).norm() < 1e-4; y = {l: reference(cam, l) for l in REF}; m = y["envmap6"][1] & y["envmap12"][1]; idx = m.nonzero(); idx = idx[torch.randperm(len(idx), device="cuda")[:npx]]; m = torch.zeros_like(m); m[idx[:, 0], idx[:, 1]] = True
        x, v, ns, nm, ok = surface(mesh, g, c6, m); a = al[:, m].T[ok]; fl, fg = f0[:, m].T[ok], gm[:, m].T[ok]; x, v, ns, nm = x[ok], v[ok], ns[ok], nm[ok]; nl = rn[:, m].T[ok]; nlu = torch.nn.functional.normalize(nl, dim=-1); rays = cam.rays_d[m][ok]; A = a.clamp_min(1e-6)
        ang = lambda p, q: torch.rad2deg(torch.arccos((p * q).sum(-1).clamp(-1, 1))); stat.append([float(ok.float().mean()), float(ang(nlu, ns).mean()), float(ang(nlu, nm).mean()), float(ang(ns, nm).mean()), float(ang(nlu, ns).median()), float(a.mean())])
        mats = {"gains": (fl[:, 2:5], (fl[:, 1:2] / A).clamp(0, 1), (fl[:, :1] / A).clamp(0, 1)), "gt": (fg[:, 2:5] / A, (fg[:, 1:2] / A).clamp(0, 1), fg[:, :1] * 0)}; norm = {"gains": nlu, "surfel": ns, "mesh": nm}
        o = integrate(mesh, x, v, norm, mats, [envs[l, "linear"] for l in REF], envs, baked, eps, nm)
        for (a_, b_, l_, t_), z in o.items(): acc.setdefault((a_, b_, *l_, t_ + 1), []).append(z)
        for nn, n_ in (("gains", nl), ("surfel", ns * a), ("mesh", nm * a)):
            for mn, f in (("gains", fl), ("gt", fg)):
                if mn == "gt": f = f / A; nq, aq = n_ / A, torch.ones_like(a)
                else: nq, aq = n_, a
                f = torch.cat([f[:, :5], torch.zeros_like(f[:, :3])], 1)
                for l in REF:
                    for k, e in (("official", off[l]), ("linear", lin_e[l])): acc.setdefault((nn, mn, l, k, 0), []).append(shade(e, f[None], nq, aq, rays)[0])
        for l in REF: ref[l].append(y[l][0][:, m].T[ok])
        cid.append(np.full(len(x), i)); print(scene, i, "hit %.4f | normal error vs surfel %.1f, vs mesh %.1f, surfel vs mesh %.1f deg" % tuple(stat[-1][:4]), f"{time.time()-t0:.0f}s", flush=True)
    rows = []; Y = {l: torch.cat(ref[l]) for l in REF}; Z = {k: torch.cat(v) for k, v in acc.items()}
    for (n, m_, l, k, t), z in Z.items():
        y = Y[l]; s = (y / z.clamp_min(1e-6)).median(0).values; e = lambda q: float((q.clamp(0, 1) - y).double().pow(2).mean()); rows.append(dict(scene=scene, light=l, N=n, M=m_, L=k, T=t, mse=e(z * s), mse_raw=e(z), scale=s.tolist()))
    json.dump(dict(scene=scene, checks=chk, stats=stat, score=SCORE, rows=rows), open(f"{OUT6}/{scene}_decomp.json", "w")); torch.save(dict(cam=np.concatenate(cid), ref={l: v.cpu() for l, v in Y.items()}, pred={k: v.half().cpu() for k, v in Z.items()}), f"{OUT6}/{scene}_decomp_px.pt")
    f = lambda **w: {l: round(next(r for r in rows if r["light"] == l and all(r[a] == b for a, b in w.items()))["mse"] ** .5, 4) for l in REF}
    print("GAINS", f(N="gains", M="gains", L="official", T=0), "| closure surfel", f(N="surfel", M="gt", L="linear", T=3), "mesh", f(N="mesh", M="gt", L="linear", T=3), f"{time.time()-t0:.0f}s")


if __name__ == "__main__": main()
