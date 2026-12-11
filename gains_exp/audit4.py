"""Audit of the primary Phase 4 result (trained operating point, captured-view budget 0.005).

Run from the GAINS clone: run_sens.sh audit4.py <scene>

Changes from perturb.py, which is left as it was:
  1. Capture Jacobian uses the same pixels as the local RMS (patch weight > 0.5). Phase 4 used weight > 0.
  2. Full-image RMS sums only over baseline foreground (alpha > 0.5). Phase 4 masked only the pixel count.
  3. The matched radius is solved by bisection on real renders. Phase 4 interpolated between six radii.
Both direction sets ("historical" and "corrected") go through 2 and 3, so each change can be separated.
"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
import csv
from perturb import *

OUT_AUDIT = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase4_audit"
EPS = .005
MASK = .5


def shading_jacobian(env, f0, rn, al, rays):
    """d rgb / d feature map for a pixel list: (N,3,8)."""
    f = f0.detach().clone().requires_grad_(True); z = shade(env, f[None], rn, al, rays)[0]
    return torch.stack([torch.autograd.grad(z[:, k].sum(), f, retain_graph=k < 2)[0] for k in range(3)], 1)


class PatchViews:
    """Pixel lists of one patch over a set of cameras."""
    def __init__(s, c, p, cams, base):
        s.c, s.p, s.v = c, p, []
        for cam, (f0, rn, al, _) in zip(cams, base):
            W, m = weights(c, cam, p["ids"])
            if not len(W): s.v.append(None); continue
            s.v.append(dict(cam=cam, m=m, W=W, q=W.sum(1) > MASK, f0=f0[:, m].T, rn=rn[:, m].T, al=al[:, m].T, rays=cam.rays_d[m]))
        s.n = sum(int(v["q"].sum()) for v in s.v if v)

    def gram(s, env, strict):
        """J^T J / (3 n). strict=True sums over the RMS mask; False over every touched pixel (the Phase 4 behaviour)."""
        G = torch.zeros(7, 7, dtype=torch.double, device="cuda")
        for v in s.v:
            if v is None: continue
            D = shading_jacobian(env, v["f0"], v["rn"], v["al"], v["rays"]); T = tangent_maps(s.c, v["cam"], s.p)[:, :, v["m"]]
            J = torch.einsum("pcf,fkp->pck", D, T); J = (J[v["q"]] if strict else J).reshape(-1, 7).double(); G += J.T @ J
        return (G / (3 * s.n)).cpu().numpy()

    @torch.no_grad()
    def rms(s, env, S, n_fg):
        """Local RMS, foreground RMS (masked numerator) and Phase 4's foreground RMS (unmasked) for rows of S."""
        e = torch.zeros(3, len(S), dtype=torch.double, device="cuda")
        for v in s.v:
            if v is None: continue
            dF, _ = dfeat(s.c, s.p, v["cam"], S); z = shade(env, v["f0"][None], v["rn"], v["al"], v["rays"])[0]
            fg = v["al"][:, 0] > .5; step = max(1, 1500000 // len(v["W"]))
            for a in range(0, len(S), step):
                d = (shade(env, v["f0"][None] + torch.einsum("nk,bkf->bnf", v["W"], dF[a:a + step]), v["rn"], v["al"], v["rays"]) - z).pow(2).sum(-1).double()
                for i, sel in enumerate((v["q"], fg, slice(None))): e[i, a:a + step] += d[:, sel].sum(1)
        return torch.stack([(e[0] / (3 * s.n)).sqrt(), (e[1] / (3 * n_fg)).sqrt(), (e[2] / (3 * n_fg)).sqrt()]).cpu().numpy()


def solve_radius(pv, env, U, n_fg, eps, iters=16):
    """First radius at which the rendered local RMS reaches eps, for unit rows U. Also Phase 4's interpolated radius."""
    T = lambda r: torch.tensor(U * r[:, None] / UNIT, dtype=torch.float32, device="cuda")
    grid = np.array([0.] + RADII); o = np.stack([np.zeros(len(U))] + [pv.rms(env, T(np.full(len(U), r)), n_fg)[0] for r in RADII], 1)
    hit = o >= eps; ok = hit.any(1); k = np.where(ok, hit.argmax(1), 1); i = np.arange(len(U))
    lo, hi = grid[k - 1].copy(), grid[k].copy(); interp = lo + (eps - o[i, k - 1]) / (o[i, k] - o[i, k - 1] + 1e-30) * (hi - lo)
    for _ in range(iters):
        mid = (lo + hi) / 2; up = pv.rms(env, T(mid), n_fg)[0] >= eps; hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    return ok, hi, np.where(ok, interp, 0.), o


def main():
    scene = sys.argv[1]; os.makedirs(OUT_AUDIT, exist_ok=True); c = Ctx(scene); envs = [c.g.env_map]
    for l in LIGHTS: c.g.set_envmap(l); envs.append(c.g.env_map)
    c.g.env_map = envs[0]; names = ["fitted"] + [os.path.basename(l).split(".")[0] for l in LIGHTS]
    ps = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False); P.rough_override = None; base = []
    with torch.no_grad():
        for cam in c.cams: o = lin(c, cam); base.append((P.keep.clone(), o["rend_normal"], o["rend_alpha"], o["render"]))
    n_fg = sum(int((b[2] > .5).sum()) for b in base); old = json.load(open(f"{R4}/{scene}.json")); rows, dirs = [], []
    for pi, p in enumerate(ps):
        p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda(); pv = PatchViews(c, p, c.cams, base); env = envs[0]
        Gs = {"historical": pv.gram(env, False), "corrected": pv.gram(env, True)}
        o = next(r for r in old["rows"] if r["op"] == "trained" and r["patch"] == pi); gerr = float(np.abs(Gs["historical"] - np.array(o["G"])).max() / np.abs(o["G"]).max())
        for tag, G in Gs.items():
            D = directions(G, np.random.default_rng(1000 + pi)); key = list(D); U = np.stack([sg * D[k] for k in key for sg in (1, -1)])
            ok, r, ri, _ = solve_radius(pv, env, U, n_fg, EPS); T = lambda x: torch.tensor(U * x[:, None] / UNIT, dtype=torch.float32, device="cuda")
            at_i = pv.rms(env, T(ri), n_fg); at = [pv.rms(e, T(r), n_fg) for e in envs]
            lin_pred = np.sqrt(np.einsum("ni,ij,nj->n", U, Gs["corrected"], U)) * r / UNIT
            for j in range(len(U)):
                x = dict(scene=scene, patch=pi, cls=p["cls"], set=tag, strategy=key[j // 2], sign=1 - 2 * (j % 2), reached=int(ok[j]), gram_relerr_vs_phase4=gerr, radius=r[j], radius_interp=ri[j],
                         capture_rms=at[0][0, j], capture_rms_at_interp=at_i[0, j], capture_rms_linear_pred=lin_pred[j], normal_share=float((U[j, :2] ** 2).sum()), n_px=pv.n)
                for l, a in zip(names, at): x[f"local_{l}"], x[f"fg_{l}"], x[f"fg_unmasked_{l}"] = a[:, j]
                rows.append(x if ok[j] else {k: (v if k in ("scene", "patch", "cls", "set", "strategy", "sign", "reached", "gram_relerr_vs_phase4", "normal_share", "n_px") else "") for k, v in x.items()})
            dirs.append(dict(scene=scene, patch=pi, set=tag, G=G.tolist(), dirs={k: D[k].tolist() for k in key if not k.startswith("P1")}))
    with open(f"{OUT_AUDIT}/{scene}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows([{k: (f"{v:.7g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])
    json.dump(dirs, open(f"{OUT_AUDIT}/{scene}_dirs.json", "w")); print("saved", scene, len(rows), "max gram err vs phase4 %.2e" % max(r["gram_relerr_vs_phase4"] for r in rows))


if __name__ == "__main__": main()
