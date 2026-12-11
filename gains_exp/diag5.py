"""Phase 5 checks. Run from the GAINS clone: run_sens.sh diag5.py <scene>

A. Positive control: plant a known correction, use our own renders as references, and see whether the oracle recovers it
   under the other light. This tests the pipeline with a perfect light and geometry model.
B. Reference sanity: baseline error against the right light, the swapped light, and the right light turned about the vertical axis.
C. Protocol diagnostics: remaining full-object error with linear HDR light and/or ground-truth albedo and roughness.
"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from oracle5 import *
import cv2, pyexr
from scene import light as LM
import nvdiffrast.torch as dr


class LinearEnv(LM.EnvLight):
    """The official light class with unclipped linear radiance: no sRGB encoding, no logit storage, no sigmoid."""
    def load(s, path):
        x = pyexr.open(path).get()[:, :, :3] if path.endswith(".exr") else cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., ::-1].copy()
        s.base.data = LM.latlong_to_cubemap(torch.from_numpy(np.ascontiguousarray(x)).float().to(s.device), [s.max_res, s.max_res], s.device)
    def __call__(s, l, mode=None, roughness=None, nv_cam=False):
        pre = l.shape[:-1]
        if len(pre) != 3:
            l = l.reshape(1, 1, -1, 3) @ s.transform.T; roughness = None if roughness is None else roughness.reshape(1, 1, -1, 1)
        l = l.contiguous()
        if mode == "diffuse": y = dr.texture(s.diffuse[None], l, filter_mode="linear", boundary_mode="cube")
        elif mode == "pure_env": y = dr.texture(s.base[None], l, filter_mode="linear", boundary_mode="cube")
        else: y = dr.texture(s.specular[0][None], l, mip=[m[None] for m in s.specular[1:]], mip_level_bias=s.get_mip(roughness)[..., 0], filter_mode="linear-mipmap-linear", boundary_mode="cube")
        return y.view(*pre, -1)


@torch.no_grad()
def linear_env(path, like):
    e = LinearEnv(path=path, device="cuda", trainable=False).cuda(); e.set_transform(like.transform); return e


@torch.no_grad()
def object_error(cams, base, gt, env, maps=None):
    """Foreground linear RMSE with and without the official per-channel median alignment."""
    Z, Y = [], []
    for i, (cam, (f0, rn, al, _), (y, m)) in enumerate(zip(cams, base, gt)):
        f = (maps[i] if maps else f0)[:, m].T.clone(); f = torch.cat([f[:, :5], torch.zeros_like(f[:, :3])], 1)
        Z.append(shade(env, f[None], rn[:, m].T, al[:, m].T, cam.rays_d[m])[0]); Y.append(y[:, m].T)
    Z, Y = torch.cat(Z), torch.cat(Y); s = (Y / Z.clamp_min(1e-6)).median(0).values; e = lambda z: float((z.clamp(0, 1) - Y).pow(2).mean().sqrt())
    return dict(aligned=e(Z * s), raw=e(Z), scale=s.tolist())


def gt_maps(cams, base):
    """Baseline maps with ground-truth albedo and roughness, metallic 0, premultiplied by alpha like the rasteriser output."""
    out = []
    for cam, (f0, rn, al, _) in zip(cams, base):
        a = torch.tensor(np.array(Image.open(cam.image_path.replace("_rgba.png", "_albedo.png")).convert("RGB")), device="cuda").float().permute(2, 0, 1) / 255
        r = torch.tensor(np.array(Image.open(cam.image_path.replace("_rgba.png", "_rough.png")).convert("L")), device="cuda").float()[None] / 255
        out.append(torch.cat([torch.zeros_like(r), r * al, srgb_to_rgb(a) * al, f0[5:8]]))
    return out


def main():
    scene = sys.argv[1]; c = Ctx(scene); envs = {"fitted": c.g.env_map}
    for l, p in REF.items(): c.g.set_envmap(p); envs[l] = c.g.env_map
    c.g.env_map = envs["fitted"]; P.rough_override = None; tc = c.sc.getTestCameras(); S = {"fit": [tc[i] for i in FIT_CAMS], "test": [tc[i] for i in TEST_CAMS]}
    base = {"cap": baselines(c, c.cams), **{k: baselines(c, v) for k, v in S.items()}}; gt = {k: {l: [reference(cam, l) for cam in v] for l in REF} for k, v in S.items()}; res = {"scene": scene}
    # B, C
    G = gt_maps(S["test"], base["test"]); E = lambda env, l, m=None: object_error(S["test"], base["test"], gt["test"][l], env, m); other = {"envmap6": "envmap12", "envmap12": "envmap6"}
    for l in REF:
        lin_e = linear_env(REF[l], envs[l]); r = dict(official=E(envs[l], l), swapped_light=E(envs[other[l]], l), linear_hdr=E(lin_e, l), gt_material=E(envs[l], l, G), gt_material_linear_hdr=E(lin_e, l, G), yaw={})
        T0 = envs[l].transform.clone()
        for deg in range(0, 360, 30):
            t = math.radians(deg); envs[l].set_transform(torch.tensor([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]], device="cuda", dtype=torch.float32) @ T0); r["yaw"][deg] = round(E(envs[l], l)["aligned"], 4)
        envs[l].set_transform(T0); res[l] = r; print(scene, l, {k: round(v["aligned"], 4) for k, v in r.items() if k != "yaw"}, "raw", {k: round(v["raw"], 4) for k, v in r.items() if k != "yaw"}, "| yaw", r["yaw"], flush=True)
    res["photo"] = object_error(c.cams, base["cap"], [(srgb_to_rgb(cam.original_image.cuda()), b[2][0] > .5) for cam, b in zip(c.cams, base["cap"])], envs["fitted"]); print("photographs, fitted light", round(res["photo"]["raw"], 4))
    # A
    ps = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)[::3]; rows = []
    for pi, p in enumerate(ps):
        p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda(); rng = np.random.default_rng(3000 + pi); v = rng.normal(size=7); v *= 1. / np.linalg.norm(v)      # planted step of 0.1
        with torch.no_grad():
            cap = PixelSet(c, p, c.cams, base["cap"]); fit, test = (PixelSet(c, p, S[k], base[k], gt[k]) for k in ("fit", "test")); vt = torch.tensor(v[None], dtype=torch.float32, device="cuda")
            for s in (fit, test): s.gt = {l: s.render(envs[l], vt)[0].clamp(0, 1) for l in REF}
        one = {l: torch.ones(3, device="cuda") for l in REF}; F = Fitter(cap, fit, envs, one); Z = np.zeros(7)
        for l in REF:
            for tau in (TAU, None):
                b = F.cem(Z, tau, l, rng); rows.append([pi, l, tau, *[1 - float(test.loss(envs[o], b, test.gt[o], one[o])[0] / test.loss(envs[o], Z, test.gt[o], one[o])[0]) for o in (l, other[l])], float(np.linalg.norm(b - v)), float(F.capture(v)[0])])
    for tau in (TAU, None):
        q = np.array([r[3:] for r in rows if r[2] == tau]); print(f"positive control, tolerance {tau}: gain on fit light {100*np.median(q[:,0]):.1f}%, on the other light {100*np.median(q[:,1]):.1f}%, min {100*q[:,1].min():.1f}%; |v - planted| / |planted| {np.median(q[:,2]):.2f}; capture change of the planted error {np.median(q[:,3]):.4f}")
    res["control"] = rows; json.dump(res, open(f"{OUT5}/{scene}_diag.json", "w"))


if __name__ == "__main__": main()
