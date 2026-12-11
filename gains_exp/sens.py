"""Phase 2/3: patch perturbations inside the official GAINS renderer, and the local Jacobian.
Run from the GAINS clone:  python sens.py <scene> [--verify]"""
import sys, os, json, math, inspect, types
from argparse import ArgumentParser, Namespace
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import gaussian_renderer as GR
from scene import Scene
from gaussian_renderer import GaussianModel
from PIL import Image

OUT = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase23"
UNIT = 0.1                                   # rad for normals, absolute for albedo / roughness / metallic
NAMES = ["n1", "n2", "aR", "aG", "aB", "rough", "metal"]


class Perturb:
    """State read by the patched renderer. Everything None/zero => official behaviour."""
    def __init__(s): s.reset()
    def reset(s):
        s.ids = None; s.s = None; s.frame = None; s.rough_override = None; s.E = None; s.geo_n = None; s.keep = None

    def _add(s, x, d):
        if s.ids is None or s.s is None: return x
        out = x.clone(); out[s.ids] = (x[s.ids] + UNIT * d).clamp(0, 1); return out
    def refl(s, x): return s._add(x, s.s[6:7] if s.s is not None else 0)
    def albedo(s, x): return s._add(x, s.s[2:5] if s.s is not None else 0)
    def rough(s, x):
        if s.rough_override is not None: x = torch.full_like(x, s.rough_override)
        return s._add(x, s.s[5:6] if s.s is not None else 0)
    def delta(s, pc, dirs):
        """Offset n' - n of the rasteriser's own (view-flipped) normals; zero outside the patch."""
        d = torch.zeros_like(pc.get_xyz)
        if s.ids is None or s.s is None: return d
        n = s.geo_n[s.ids]; sign = torch.where((n * -dirs[s.ids]).sum(-1, keepdim=True) >= 0, 1., -1.)
        w = UNIT * (s.s[0] * s.frame[1] + s.s[1] * s.frame[2])     # tangent displacement of the mean normal
        ax = torch.linalg.cross(s.frame[0], w); z = torch.zeros_like(ax[0])
        K = torch.stack([z, -ax[2], ax[1], ax[2], z, -ax[0], -ax[1], ax[0], z]).view(3, 3)
        d = d.clone(); d[s.ids] = sign * (n @ (torch.matrix_exp(K) - torch.eye(3, device=n.device)).T)
        return d
    def maps(s, f):
        s.keep = f
        return f if s.E is None else f + s.E


P = Perturb()


def patched_renderer():
    src = inspect.getsource(GR.render_pbr)
    for a, b in [
        ("refl = pc.get_refl\n", "refl = PERTURB.refl(pc.get_refl)\n"),
        ("ori_color = pc.get_ori_color\n", "ori_color = PERTURB.albedo(pc.get_ori_color)\n"),
        ("roughness = pc.get_rough\n", "roughness = PERTURB.rough(pc.get_rough)\n"),
        ("normals = pc.get_normal_2(scaling_modifier, dir_pp_normalized)\n", "normals = PERTURB.delta(pc, dir_pp_normalized)\n"),
        ("render_sh = rendered_image\n", "render_sh = rendered_image\n    rendered_features = PERTURB.maps(rendered_features)\n"),
        ("normal_map = render_normal.permute(1,2,0)\n", "normal_map = (render_normal + shading_normals).permute(1,2,0)\n"),
    ]:
        assert src.count(a) == 1, f"patch target not unique: {a!r}"
        src = src.replace(a, b)
    ns = dict(GR.__dict__); ns["PERTURB"] = P
    exec(compile(src, "render_pbr_patched", "exec"), ns)
    return ns["render_pbr"]


def load(scene):
    a = eval(open(f"output/syn4r/{scene}/cfg_args").read(), {"Namespace": Namespace}); a.eval = True
    g = GaussianModel(a.sh_degree, args=a)
    sc = Scene(a, g, load_iteration=23000, shuffle=False, skip_train=False, test=True)
    T = torch.tensor([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=torch.float32, device="cuda")
    g.env_map.set_transform(T)
    for p in [g._xyz, g._refl_strength, g._roughness, g._ori_color, g._features_dc, g._features_rest, g._scaling, g._rotation, g._opacity]:
        p.requires_grad_(False)
    for p in g.env_map.parameters(): p.requires_grad_(False)
    g.env_map.build_mips()
    P.reset(); P.geo_n = torch.nn.functional.normalize(g.get_covariance(1.0)[:, 2, :3], dim=-1)
    return a, g, sc


class Ctx:
    def __init__(c, scene):
        c.scene = scene; c.a, c.g, c.sc = load(scene); c.bg = torch.zeros(3, device="cuda")
        c.cams = c.sc.getTrainCameras(); assert len(c.cams) == 8, len(c.cams)
        c.new = patched_renderer()
    def R(c, cam, f=None): return (f or c.new)(cam, c.g, c.a, c.bg, srgb=True, opt=c.a, render_seg=False, scene_level=c.a.scene_level)


# ---------------------------------------------------------------- patches
@torch.no_grad()
def gt_roughness(c, every=4):
    """Median ground-truth roughness per Gaussian from depth-tested projection into test views (labels only)."""
    x = c.g.get_xyz; acc = []
    for cam in c.sc.getTestCameras()[::every]:
        d = c.R(cam, GR.render_pbr); H, W = d["surf_depth"].shape[-2:]
        h = torch.cat([x, torch.ones_like(x[:, :1])], 1); z = (h @ cam.world_view_transform)[:, 2]
        q = h @ cam.full_proj_transform; u = ((q[:, 0] / q[:, 3] + 1) * W / 2 - .5).round().long(); v = ((q[:, 1] / q[:, 3] + 1) * H / 2 - .5).round().long()
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); u = u.clamp(0, W - 1); v = v.clamp(0, H - 1)
        ok &= ((z - d["surf_depth"][0, v, u]).abs() < 0.01 * z) & (d["rend_alpha"][0, v, u] > .9)
        f = cam.image_path.replace("_rgba.png", "_rough.png"); assert f != cam.image_path and os.path.exists(f), cam.image_path
        rgba = np.array(Image.open(cam.image_path)); rr = np.array(Image.open(f).convert("L"))
        assert rr.shape == (H, W); rr = torch.tensor(rr / 255., device="cuda", dtype=torch.float32); al = torch.tensor(rgba[..., 3] > 250, device="cuda")
        acc.append(torch.where(ok & al[v, u], rr[v, u], torch.nan))
    A = torch.stack(acc); return A.nanmedian(0).values, (~A.isnan()).sum(0)


@torch.no_grad()
def patch_weight(c, cam, ids):
    """Blend weight of the patch in each pixel, through the same rasteriser (metallic channel trick)."""
    col = torch.zeros_like(c.g.get_xyz); col[ids] = 1.
    tf = tangent_maps(c, cam, None, custom=torch.cat([col, col, col[:, :2]], 1)); return tf[0]


@torch.no_grad()
def raster_features(c, cam, feat):
    """Blend arbitrary 8-channel per-Gaussian features with the official rasteriser and weights."""
    keep = {}
    class Q(Perturb):
        def refl(s, x): return feat[:, 0:1]
        def rough(s, x): return feat[:, 1:2]
        def albedo(s, x): return feat[:, 2:5]
        def delta(s, pc, d): return feat[:, 5:8]
        def maps(s, f): keep["f"] = f.clone(); raise StopIteration
    ns = c.new.__globals__; old = ns["PERTURB"]; ns["PERTURB"] = Q()
    try: c.R(cam)
    except StopIteration: pass
    finally: ns["PERTURB"] = old
    return keep["f"]


def tangent_maps(c, cam, patch, custom=None):
    if custom is not None: return raster_features(c, cam, custom)
    ids, fr = patch["ids"], patch["frame"]; n = P.geo_n[ids]
    dirs = torch.nn.functional.normalize(c.g.get_xyz[ids] - cam.camera_center, dim=-1)
    sg = torch.where((n * -dirs).sum(-1, keepdim=True) >= 0, 1., -1.)
    f = torch.zeros(len(c.g.get_xyz), 8, device="cuda"); f[ids, 0] = UNIT
    for k in (0, 1): f[ids, 1 + 3 * k:4 + 3 * k] = UNIT * sg * torch.linalg.cross(torch.linalg.cross(fr[0], fr[1 + k]).expand_as(n), n, dim=-1)
    m = raster_features(c, cam, f)                       # [mask*unit, dn/ds1, dn/ds2, 0]
    T = torch.zeros(8, 7, *m.shape[1:], device="cuda")   # map channel x parameter
    T[5:8, 0] = m[1:4]; T[5:8, 1] = m[4:7]
    for k in range(3): T[2 + k, 2 + k] = m[0]
    T[1, 5] = m[0]; T[0, 6] = m[0]
    return T


@torch.no_grad()
def choose_patches(c, per=6, rad=0.035, seed=0):
    x = c.g.get_xyz; gr, cnt = gt_roughness(c); op = c.g.get_opacity[:, 0]
    good = (cnt >= 3) & (op > .5) & ~gr.isnan(); gi = good.nonzero()[:, 0]
    lo, hi = torch.quantile(x[gi], .01, 0), torch.quantile(x[gi], .99, 0); R = rad * (hi - lo).norm()
    rng = torch.Generator().manual_seed(seed); perm = gi[torch.randperm(len(gi), generator=rng).cuda()]
    out = []; n_by = {}
    for sd in perm[:4000].tolist():
        nd = P.geo_n @ P.geo_n[sd]
        ids = ((x - x[sd]).norm(dim=-1) < R) & (nd.abs() > math.cos(math.pi / 4)); ids &= op > .1
        lab = gr[ids & good]
        if len(lab) < 20: continue
        med = lab.median().item(); s = lab.sort().values; mid = (torch.quantile(lab, .1) + torch.quantile(lab, .9)) / 2
        frac = (lab > mid).float().mean().item()
        if torch.quantile(lab, .9) - torch.quantile(lab, .1) > .3:
            if not .2 <= frac <= .8: continue
            cls = "mixed"
        else: cls = "glossy" if med <= .35 else ("diffuse" if med >= .7 else "semi")
        if n_by.get(cls, 0) >= per: continue
        if any((x[sd] - x[o["seed"]]).norm() < 2 * R for o in out if o["cls"] == cls): continue
        ids = ids.nonzero()[:, 0]
        px = [int((patch_weight(c, cam, ids) > .5).sum()) for cam in c.cams]
        if sum(p >= 100 for p in px) < 2: continue
        # consistently oriented normals -> mean normal and a deterministic tangent frame
        n = P.geo_n[ids] * torch.sign(nd[ids])[:, None]; n0 = torch.nn.functional.normalize(n.mean(0), dim=0)
        up = torch.tensor([0., 0., 1.], device="cuda"); up = up if abs(float(n0 @ up)) < .95 else torch.tensor([1., 0., 0.], device="cuda")
        t1 = torch.nn.functional.normalize(up - n0 * (n0 @ up), dim=0); t2 = torch.linalg.cross(n0, t1)
        out.append(dict(seed=sd, cls=cls, ids=ids, frame=torch.stack([n0, t1, t2]), px=px, gt=med, gt10=float(torch.quantile(lab, .1)), gt90=float(torch.quantile(lab, .9))))
        n_by[cls] = n_by.get(cls, 0) + 1
    return out, float(R)


# ---------------------------------------------------------------- Jacobian
def map_derivs(c, cam):
    """d rgb / d (8 feature maps) per pixel: exact, as shading is per pixel. Returns (3,8,H,W), image."""
    with torch.no_grad(): H, W = c.R(cam)["render"].shape[-2:]
    P.E = torch.zeros(8, H, W, device="cuda", requires_grad=True)
    im = c.R(cam)["render"]; D = torch.stack([torch.autograd.grad(im[k].sum(), P.E, retain_graph=k < 2)[0] for k in range(3)])
    P.E = None; return D, im.detach()


def jac_ad(c, patch, D):
    """J restricted to pixels the patch touches: list over views of (npix,3,7)."""
    rows = []; idx = []
    for cam, d in zip(c.cams, D):
        T = tangent_maps(c, cam, patch); m = T[0, 6] > 0
        rows.append(torch.einsum("cfp,fkp->pck", d[:, :, m], T[:, :, m])); idx.append(m)
    return rows, idx


@torch.no_grad()
def render_s(c, patch, s, cams=None):
    P.ids, P.frame, P.s = patch["ids"], patch["frame"], torch.as_tensor(s, dtype=torch.float32, device="cuda")
    out = [c.R(cam)["render"] for cam in (cams or c.cams)]; P.ids = P.s = P.frame = None; return out


def jac_fd(c, patch, idx, h):
    cols = [];
    for k in range(7):
        e = np.zeros(7); e[k] = h; a, b = render_s(c, patch, e), render_s(c, patch, -e)
        cols.append([((u - v) / (2 * h))[:, m].T for u, v, m in zip(a, b, idx)])
    return [torch.stack([cols[k][v] for k in range(7)], -1) for v in range(len(idx))]


def main():
    ap = ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); c = Ctx(a.scene); rep = {"scene": a.scene}
    # ---- zero-perturbation identity, every output the renderer returns
    patches, Rr = choose_patches(c); rep["radius"] = Rr
    worst = {"repeat": 0., "patched": 0., "zero_s": 0.}; neq = 0
    with torch.no_grad():
        for cam in c.cams:
            o = c.R(cam, GR.render_pbr); o2 = c.R(cam, GR.render_pbr); n = c.R(cam)
            P.ids, P.frame, P.s = patches[0]["ids"], patches[0]["frame"], torch.zeros(7, device="cuda"); z = c.R(cam); P.ids = P.s = P.frame = None
            for k in ["render", "base_color_map", "roughness_map", "refl_strength_map", "rend_normal", "rend_alpha", "surf_depth", "render_image_env"]:
                for tag, q in [("repeat", o2), ("patched", n), ("zero_s", z)]: worst[tag] = max(worst[tag], float((o[k] - q[k]).abs().max()))
            neq += int((o["render"] != n["render"]).sum())
        # a normal perturbation must change the image and leave geometry outputs alone
        P.ids, P.frame, P.s = patches[0]["ids"], patches[0]["frame"], torch.tensor([1., 0, 0, 0, 0, 0, 0], device="cuda"); v = int(np.argmax(patches[0]["px"])); cam = c.cams[v]
        o, z = c.R(cam, GR.render_pbr), c.R(cam); P.ids = P.s = P.frame = None
        geo = {k: float((o[k] - z[k]).abs().max()) for k in ["render", "rend_alpha", "surf_depth", "surf_normal", "rend_normal", "base_color_map", "roughness_map"]}
    rep["zero_check_max_abs"] = worst; rep["zero_check_pixels_different"] = neq; rep["normal_step_max_abs_change"] = geo
    print("patches", len(patches), {k: sum(p["cls"] == k for p in patches) for k in ["diffuse", "glossy", "semi", "mixed"]}); print(json.dumps(rep, indent=1))

    res = {"rep": rep, "patches": []}
    for op, ro in [("A", None), ("B", 0.3)]:
        P.rough_override = ro; D = []; I = []
        for cam in c.cams: d, im = map_derivs(c, cam); D.append(d); I.append(im)
        for i, p in enumerate(patches):
            J, idx = jac_ad(c, p, D); N = sum(p["px"]); sc = 1 / math.sqrt(3 * N)
            Jf = torch.cat([j.reshape(-1, 7) for j in J]).double(); assert torch.isfinite(Jf).all()
            G = (Jf.T @ Jf * sc * sc).cpu().numpy()      # 7x7 Gram matrix: holds everything the SVD needs
            r = dict(i=i, op=op, cls=p["cls"], gt=p["gt"], gt10=p["gt10"], gt90=p["gt90"], n_gauss=len(p["ids"]), px=p["px"], G=G.tolist())
            r["fit_rms"] = float(torch.cat([((im - cam.original_image.cuda())[:, patch_weight(c, cam, p["ids"]) > .5]).flatten() for im, cam in zip(I, c.cams)]).pow(2).mean().sqrt())
            ids = p["ids"]; r["state"] = dict(albedo=c.g.get_ori_color[ids].mean(0).tolist(), rough=float(P.rough(c.g.get_rough)[ids].median()), metal=float(c.g.get_refl[ids].median()))
            S = np.linalg.svd(Jf.cpu().numpy() * sc, compute_uv=False); r["sigma"] = S.tolist()
            # finite steps through the full renderer
            fd = {}
            for h in ([.02, .1, .5, 1.] if a.verify or i % 3 == 0 else []):
                F = torch.cat([j.reshape(-1, 7) for j in jac_fd(c, p, idx, h)]).double()
                fd[h] = dict(G=(F.T @ F * sc * sc).cpu().numpy().tolist(), col_cos=[float((F[:, k] @ Jf[:, k]) / (F[:, k].norm() * Jf[:, k].norm() + 1e-30)) for k in range(7)],
                             col_ratio=[float(F[:, k].norm() / (Jf[:, k].norm() + 1e-30)) for k in range(7)])
            if fd:                                       # one-sided: avoids the [0,1] bound that halves central differences
                for h in (.002, .01):
                    with torch.no_grad():
                        cols = []
                        for k in range(7):
                            e = np.zeros(7); e[k] = h; q = render_s(c, p, e); cols.append(torch.cat([(((u - v) / h)[:, m].T).reshape(-1) for u, v, m in zip(q, I, idx)]))
                        F = torch.stack(cols, -1).double()
                    fd[f"fwd{h}"] = dict(col_cos=[float((F[:, k] @ Jf[:, k]) / (F[:, k].norm() * Jf[:, k].norm() + 1e-30)) for k in range(7)], col_ratio=[float(F[:, k].norm() / (Jf[:, k].norm() + 1e-30)) for k in range(7)])
                r["fd"] = fd
            if i % 3 == 0:                               # independent: reverse mode through Gaussians + rasteriser
                P.ids, P.frame = p["ids"], p["frame"]; s = torch.zeros(7, device="cuda", requires_grad=True); P.s = s; g = torch.zeros(7, dtype=torch.double); tot = torch.zeros(7, dtype=torch.double)
                gen = torch.Generator("cuda").manual_seed(1)
                for cam, m, j in zip(c.cams, idx, J):
                    w = torch.randn(3, *m.shape, generator=gen, device="cuda"); im = c.R(cam)["render"]
                    g += torch.autograd.grad((im * w).sum(), s)[0].double().cpu(); tot += torch.einsum("pck,cp->k", j, w[:, m]).double().cpu()
                P.ids = P.s = P.frame = None; r["reverse_relerr"] = ((g - tot).abs() / (Jf.norm(dim=0).cpu() + 1e-12)).tolist()
            # actual image change for a full unit step along each right singular vector
            V = np.linalg.eigh(G)[1][:, ::-1]; base = I; r["step"] = []
            for k in (0, 4, 5, 6):
                for sg in (1, -1):
                    im = render_s(c, p, sg * V[:, k]); r["step"].append([k, sg, float(math.sqrt(sum(float((x - y)[:, m].double().pow(2).sum()) for x, y, m in zip(im, base, idx))) * sc)])
            res["patches"].append(r)
        P.rough_override = None
    torch.save([{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in p.items()} for p in patches], f"{OUT}/{a.scene}_patches.pt")
    json.dump(res, open(f"{OUT}/{a.scene}.json", "w")); print("saved", a.scene)


if __name__ == "__main__": main()
