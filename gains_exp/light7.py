"""Phase 7: one fitting light against two, scored under a third. Protocol: experiments/PHASE7_PROTOCOL.md
Run from the GAINS clone: run_sens.sh light7.py <scene> [patch indices, comma separated, for a code test]"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from diag5 import *

OUT7 = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase7"
SETS = {"even": FIT_CAMS[::2], "odd": FIT_CAMS[1::2], "extra": [2 + 12 * i for i in range(16)], "new": TEST_CAMS}
LS = ("C", "envmap6", "envmap12"); F16 = ("even", "odd"); F32 = F16 + ("extra",); TAUS7 = (TAU, .02)


def ref3(cam):
    """References of one camera under the three lights with one shared mask."""
    x = torch.tensor(np.array(Image.open(cam.image_path).convert("RGBA")), device="cuda").float() / 255; r = {"C": (srgb_to_rgb(x[..., :3] * x[..., 3:]).permute(2, 0, 1), x[..., 3] >= 250 / 255), **{l: reference(cam, l) for l in REF}}
    m = r["C"][1] & r["envmap6"][1] & r["envmap12"][1]; return {l: (r[l][0], m) for l in LS}


def conditions():
    """name -> list of (light, camera sets); every fold reads its conditions from this table."""
    J = {}
    for l in LS: J[f"one16|{l}"] = [(l, F16)]; J[f"one32|{l}"] = [(l, F32)]
    for a, b in (("C", "envmap6"), ("C", "envmap12"), ("envmap6", "envmap12")): J[f"two|{a}|{b}"] = [(a, F16), (b, F16)]; J[f"eq1|{a}|{b}"] = [(a, ("even",)), (b, ("odd",))]; J[f"eq2|{a}|{b}"] = [(a, ("odd",)), (b, ("even",))]
    J["all3"] = [(l, F16) for l in LS]; return J


class Cost:
    """Capture-limited search cost: RMS over lights of error relative to the unchanged baseline on the same pixels."""
    def __init__(s, ps, envs, scale): s.ps, s.envs, s.scale = ps, envs, scale
    def rms(s, S, l, sets, scale=None):
        n = np.array([s.ps[k].n for k in sets], float); q = [s.ps[k].loss(s.envs[l], S, s.ps[k].gt[l], (scale or s.scale)[l]) ** 2 for k in sets if s.ps[k].n]; return np.sqrt(sum(a * b for a, b in zip(n[n > 0], q)) / n.sum())


class Oracle(Fitter):
    def __init__(s, cap, envs, cost): super().__init__(cap, None, envs, None); s.C = cost; s.b = {}
    def cost(s, S, job):
        out = 0
        for l, sets in job:
            if (l, sets) not in s.b: s.b[l, sets] = s.C.rms(np.zeros(7), l, sets)[0]
            out = out + (s.C.rms(S, l, sets) / s.b[l, sets]) ** 2
        return np.sqrt(out / len(job))


@torch.no_grad()
def file_scale(c, env, path):
    """Exposure factor from the light file only: linear over official render of the unchanged model at the capture views."""
    e = linear_env(path, env); old = c.g.env_map; r = []
    for cam in c.cams:
        c.g.env_map = env; a = lin(c, cam); c.g.env_map = e; b = lin(c, cam); m = a["rend_alpha"][0] > .5; r.append((b["render"] / a["render"].clamp_min(1e-6))[:, m])
    c.g.env_map = old; return torch.cat(r, 1).median(1).values


def main():
    scene = sys.argv[1]; only = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else None; os.makedirs(OUT7, exist_ok=True); tag = scene + ("_test" if only else ""); t0 = time.time(); c = Ctx(scene); P.rough_override = None; fitted = c.g.env_map; T0 = fitted.transform.clone(); envs = {"fitted": fitted, "C": fitted}; sc = {"C": torch.ones(3, device="cuda")}
    for l, p in REF.items(): c.g.set_envmap(p); envs[l] = c.g.env_map; envs[l].set_transform(T0); c.g.env_map = fitted; sc[l] = file_scale(c, envs[l], p)
    tc = c.sc.getTestCameras(); cams = {k: [tc[i] for i in v] for k, v in SETS.items()}
    for k, v in SETS.items(): assert all(os.path.basename(a.image_path).startswith(f"{i:03d}_") for i, a in zip(v, cams[k]))
    gt = {k: [ref3(cam) for cam in v] for k, v in cams.items()}; gt = {k: {l: [x[l] for x in v] for l in LS} for k, v in gt.items()}; base = {"cap": baselines(c, c.cams), **{k: baselines(c, v) for k, v in cams.items()}}
    with torch.no_grad(): off = {k: {l: alignment(c, sum((cams[j] for j in js), []), sum((gt[j][l] for j in js), []), envs[l]) for l in LS} for k, js in (("fit", F16), ("new", ("new",)))}
    J = conditions(); Z = np.zeros(7); res = dict(scene=scene, file_scale={l: v.tolist() for l, v in sc.items()}, official_scale={k: {l: v.tolist() for l, v in d.items()} for k, d in off.items()}, conditions={k: [(l, list(s)) for l, s in v] for k, v in J.items()}, patches=[], rows=[]); print(scene, "file scale", res["file_scale"], f"{time.time()-t0:.0f}s", flush=True)
    for pi, p in enumerate(torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)):
        if only and pi not in only: continue
        p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda()
        with torch.no_grad():
            cap = PixelSet(c, p, c.cams, base["cap"]); ps = {k: PixelSet(c, p, cams[k], base[k], gt[k]) for k in SETS}; n = {k: v.n for k, v in ps.items()}; ok = n["even"] + n["odd"] >= MINPX and n["new"] >= MINPX; half = min(n["even"], n["odd"]) >= 50
            f0 = torch.cat([ps[k].f0 for k in F16]); spec = float(np.nan_to_num(np.mean([(shade(envs["envmap12"], q.f0[None], q.rn, q.al, q.rays)[0] - envs["envmap12"](torch.nn.functional.pad(q.rn / q.al.clamp_min(1e-6), (0, 0)).contiguous(), mode="diffuse").view(-1, 3) * q.f0[:, 2:5] * (1 - q.f0[:, :1])).mean().item() for q in (ps[k] for k in F16) if q.n])))
        res["patches"].append(dict(patch=pi, cls=p["cls"], n=n, n_cap=cap.n, included=ok, half=half, specular=spec))
        if not ok: print(scene, pi, "excluded", n, flush=True); continue
        C = Cost(ps, envs, sc); F = Oracle(cap, envs, C); score = lambda v, l, sets, s: 1 - float(C.rms(v, l, sets, s)[0] / C.rms(Z, l, sets, s)[0])
        res["patches"][-1]["base"] = {f"{k}|{l}": float(C.rms(Z, l, s)[0]) for k, s in (("fit", F16), ("new", ("new",))) for l in LS}
        for name, job in J.items():
            if name.startswith("eq") and not half: continue
            for tau in TAUS7:
                rng = np.random.default_rng(7000 + pi); v = min((F.cem(Z, tau, job, rng) for _ in range(2)), key=lambda q: F.cost(q, job)[0])
                r = dict(scene=scene, patch=pi, cls=p["cls"], cond=name, tau=tau, v=np.round(v, 5).tolist(), step=float(np.linalg.norm(v)) * UNIT, capture=float(F.capture(v)[0]), clipped=cap.clipped(v), fit_gain=1 - float(F.cost(v, job)[0]))
                for l in LS: r[f"fit|{l}"] = score(v, l, F16, sc); r[f"new|{l}"] = score(v, l, ("new",), sc); r[f"fit_off|{l}"] = score(v, l, F16, off["fit"]); r[f"new_off|{l}"] = score(v, l, ("new",), off["new"])
                res["rows"].append(r)
        json.dump(res, open(f"{OUT7}/{tag}.json", "w")); print(scene, pi, p["cls"], n, f"{time.time()-t0:.0f}s", flush=True)
    print("saved", tag)


if __name__ == "__main__": main()
