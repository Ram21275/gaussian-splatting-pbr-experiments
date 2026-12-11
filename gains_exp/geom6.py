"""Phase 6, step 1: dense reference geometry for one object. Run from the GAINS clone: run_sens.sh geom6.py <scene> [iters]

2D Gaussian surfels fitted to all clean train views and the test views that are NOT score cameras (RGB under the capture light,
albedo, roughness, silhouette). Relit images are never read. Saves a fused mesh and the surfels.
"""
import sys, os, json, math, time; sys.path.insert(0, os.getcwd())
import numpy as np, torch, pyexr, open3d as o3d
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from simple_knn._C import distCUDA2
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.loss_utils import ssim

RAW = "/media/kavinder/hdd3/RAM/gaussian-splatting/data/syn4r_raw/Synthetic4Relight"
OUT6 = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase6"
SCORE = [11 + 12 * i for i in range(16)]
enc = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-4, None) ** (1 / 2.4) - .055)


class Cam:
    """Pinhole camera from a Blender matrix; same conventions as the official loader."""
    def __init__(s, M, fov, W=800, H=800):
        c2w = np.array(M, dtype=np.float64); c2w[:3, 1:3] *= -1; w2c = np.linalg.inv(c2w); s.W, s.H, s.fov = W, H, fov
        s.V = torch.tensor(getWorld2View2(w2c[:3, :3].T, w2c[:3, 3])).float().T.cuda(); pr = getProjectionMatrix(znear=.01, zfar=100., fovX=fov, fovY=fov).T.cuda()
        s.P = s.V @ pr; s.c = s.V.inverse()[3, :3]; s.f = W / (2 * math.tan(fov / 2)); s.w2c = w2c
        v, u = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
        s.rays = torch.stack([(u - W / 2 + .5) / s.f, (v - H / 2 + .5) / s.f, torch.ones_like(u)], -1) @ s.V[:3, :3].T      # z component 1 in camera space


def read(scene):
    D = f"{RAW}/{scene}"; out = []
    for sp in ("train", "test"):
        t = json.load(open(f"{D}/transforms_{sp}.json")); fr = t["frames"]
        out += [(sp, int(os.path.basename(f["file_path"])), f["transform_matrix"], t["camera_angle_x"]) for f in fr]
    out = [x for x in out if not (x[0] == "test" and x[1] in SCORE)]
    def one(x):
        sp, i, M, fov = x; b = f"{D}/{sp}/{i:03d}"
        if sp == "train":
            e = pyexr.open(b + "_rgb.exr").get()[..., :3]; m = np.array(Image.open(b + "_mask.png")); m = (m if m.ndim == 2 else m[..., 0]) > 127; return enc(np.clip(e, 0, 1)) * m[..., None], m.astype(np.float32), None, None
        r = np.array(Image.open(b + "_rgba.png")) / 255.; a = np.array(Image.open(b + "_albedo.png").convert("RGB")) / 255.; g = np.array(Image.open(b + "_rough.png").convert("L")) / 255.
        return r[..., :3] * r[..., 3:], r[..., 3], a * r[..., 3:], g * r[..., 3]
    with ThreadPoolExecutor(16) as ex: im = list(ex.map(one, out))
    u8 = lambda z: None if z is None else torch.from_numpy((np.clip(z, 0, 1) * 255).round().astype(np.uint8))
    return [(Cam(M, fov), *[u8(z) for z in v]) for (_, _, M, fov), v in zip(out, im)]


def hull(views, n=160, B=1.6):
    """Visual-hull surface points. Silhouettes only."""
    t = torch.linspace(-B, B, n, device="cuda"); X = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3); ok = torch.ones(len(X), dtype=torch.bool, device="cuda")
    for cam, _, m, *_ in views:
        q = (X @ cam.V[:3, :3] + cam.V[3, :3]); u = (q[:, 0] / q[:, 2] * cam.f + cam.W / 2 - .5).round().long(); v = (q[:, 1] / q[:, 2] * cam.f + cam.H / 2 - .5).round().long()
        i = (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H); mm = F.max_pool2d(m.cuda().float()[None, None], 5, 1, 2)[0, 0] > 100; ok &= ~i | mm[v.clamp(0, cam.H - 1), u.clamp(0, cam.W - 1)]
    g = ok.view(n, n, n).float()[None, None]; er = -F.max_pool3d(-g, 3, 1, 1); s = ((g - er)[0, 0] > 0).reshape(-1); return X[s], t[1] - t[0]


class Surfels:
    def __init__(s, x, N=250000):
        i = torch.randint(len(x), (N,), device="cuda"); x = x[i] + (torch.rand(N, 3, device="cuda") - .5) * .02; d = distCUDA2(x).clamp_min(1e-8).sqrt()
        P = dict(x=x, sc=torch.log(d)[:, None].repeat(1, 2), q=torch.randn(N, 4, device="cuda"), op=torch.full((N, 1), -2.2, device="cuda"), sh0=torch.zeros(N, 1, 3, device="cuda"), shr=torch.zeros(N, 8, 3, device="cuda"), ft=torch.zeros(N, 4, device="cuda"))
        s.p = {k: v.clone().requires_grad_(True) for k, v in P.items()}; lr = dict(x=1.6e-4 * 2, sc=5e-3, q=1e-3, op=.05, sh0=2.5e-3, shr=1.25e-4, ft=.01); s.lr = lr
        s.opt = torch.optim.Adam([dict(params=[v], lr=lr[k], name=k) for k, v in s.p.items()], eps=1e-15)
    def render(s, cam, deg=2):
        p = s.p; st = GaussianRasterizationSettings(image_height=cam.H, image_width=cam.W, tanfovx=math.tan(cam.fov / 2), tanfovy=math.tan(cam.fov / 2), bg=torch.zeros(3, device="cuda"), scale_modifier=1., viewmatrix=cam.V, projmatrix=cam.P, sh_degree=deg, campos=cam.c, prefiltered=False, debug=False)
        _, rgb, ft, _, al = GaussianRasterizer(st)(means3D=p["x"], means2D=torch.zeros_like(p["x"]), shs=torch.cat([p["sh0"], p["shr"]], 1), features=torch.cat([torch.sigmoid(p["ft"]), torch.zeros_like(p["ft"])], 1), opacities=torch.sigmoid(p["op"]), scales=torch.exp(p["sc"]), rotations=F.normalize(p["q"]))
        a = al[1:2]; n = (al[2:5].permute(1, 2, 0) @ cam.V[:3, :3].T); d = torch.nan_to_num(al[0:1] / a, 0, 0); med = torch.nan_to_num(al[5:6], 0, 0)
        return dict(rgb=rgb, ft=ft[:4], a=a, n=n, d=d, med=med, dist=al[6:7])
    @torch.no_grad()
    def relocate(s, ext):
        """Move dead surfels next to live ones (fixed budget, no densification thresholds)."""
        o = torch.sigmoid(s.p["op"])[:, 0]; big = torch.exp(s.p["sc"]).max(1).values > .05 * ext; dead = ((o < .02) | big).nonzero()[:, 0]
        if not len(dead): return 0
        w = o.clone(); w[dead] = 0; src = torch.multinomial(w * torch.exp(s.p["sc"]).max(1).values, len(dead), replacement=True)
        for k, v in s.p.items():
            v[dead] = v[src]; st = s.opt.state[v]
            if st: st["exp_avg"][dead] = 0; st["exp_avg_sq"][dead] = 0
        R = torch.exp(s.p["sc"][src]).mean(1, keepdim=True); s.p["x"][dead] += torch.randn(len(dead), 3, device="cuda") * R * .7; s.p["sc"][dead] -= .3; s.p["sc"][src] -= .15; return len(dead)


def normal_from_depth(cam, d):
    X = cam.c + d[0][..., None] * cam.rays; n = torch.zeros_like(X); n[1:-1, 1:-1] = F.normalize(torch.linalg.cross(X[2:, 1:-1] - X[:-2, 1:-1], X[1:-1, 2:] - X[1:-1, :-2]), dim=-1); return n


@torch.no_grad()
def fuse(G, V, x, n=448):
    """Dense truncated signed distance fusion on the GPU, then marching cubes."""
    from skimage.measure import marching_cubes
    lo, hi = x.min(0).values - .03, x.max(0).values + .03; h = float((hi - lo).max()) / n; dim = ((hi - lo) / h).ceil().long().tolist(); D = torch.zeros(dim, device="cuda"); W = torch.zeros(dim, device="cuda"); tr = 5 * h
    ax = [lo[i] + h * (torch.arange(dim[i], device="cuda") + .5) for i in range(3)]; gy, gz = torch.meshgrid(ax[1], ax[2], indexing="ij")
    for cam, _, A, *_ in V:
        o = G.render(cam, 0); d = torch.where((o["a"][0] > .5) & (A.cuda() > 127), o["d"][0], 0.); out = A.cuda() < 5
        for a in range(0, dim[0], 64):
            X = torch.stack([ax[0][a:a + 64, None, None].expand(-1, *gy.shape), gy.expand(len(ax[0][a:a + 64]), -1, -1), gz.expand(len(ax[0][a:a + 64]), -1, -1)], -1); q = X @ cam.V[:3, :3] + cam.V[3, :3]; z = q[..., 2]
            u = (q[..., 0] / z * cam.f + cam.W / 2 - .5).round().long(); v = (q[..., 1] / z * cam.f + cam.H / 2 - .5).round().long(); i = (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H); u, v = u.clamp(0, cam.W - 1), v.clamp(0, cam.H - 1); dd = d[v, u]; s = dd - z
            ok = i & (((dd > 0) & (s > -tr)) | out[v, u]); s = torch.where(out[v, u], tr, s).clamp(-tr, tr) / tr; D[a:a + 64] += torch.where(ok, s, 0.); W[a:a + 64] += ok
    f = torch.where(W > 0, D / W.clamp_min(1), -1.).cpu().numpy(); vt, tri, _, _ = marching_cubes(f, 0.); m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(lo.cpu().numpy() + h * (vt + .5)), o3d.utility.Vector3iVector(tri.astype(np.int32)))
    lab, cnt, _ = m.cluster_connected_triangles(); cnt = np.asarray(cnt); m.remove_triangles_by_mask(cnt[np.asarray(lab)] < max(200, .002 * cnt.max())); m.remove_unreferenced_vertices(); m = m.filter_smooth_taubin(5); m.compute_vertex_normals()
    cen = np.asarray(m.vertices); print("mesh normals pointing outward (share, from signed field)", round(float((np.asarray(m.vertex_normals) * (cen - cen.mean(0))).sum(1).__gt__(0).mean()), 3)); return m


def main():
    scene = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; os.makedirs(OUT6, exist_ok=True); torch.manual_seed(0); t0 = time.time()
    V = read(scene); x, h = hull(V); ext = float((x.max(0).values - x.min(0).values).norm()); print(scene, len(V), "views, hull points", len(x), "extent", round(ext, 2), f"{time.time()-t0:.0f}s", flush=True)
    G = Surfels(x)
    if T == 0: G.p = {k: v.cuda() for k, v in torch.load(f"{OUT6}/{scene}_surfels.pt", weights_only=True).items()}
    rng = np.random.default_rng(0); order = []; up = lambda z: z.cuda(non_blocking=True).float() / 255
    for it in range(1, T + 1):
        if not order: order = list(rng.permutation(len(V)))
        cam, I, A, al, ro = V[order.pop()]; G.opt.param_groups[0]["lr"] = G.lr["x"] * .01 ** (it / T); o = G.render(cam, min(2, it // 2000))
        I, A = up(I).permute(2, 0, 1), up(A)[None]; L = .8 * (o["rgb"] - I).abs().mean() + .2 * (1 - ssim(o["rgb"], I)) + .5 * (o["a"] - A).abs().mean()
        if al is not None: L = L + (o["ft"][:3] - up(al).permute(2, 0, 1)).abs().mean() + .5 * (o["ft"][3] - up(ro)).abs().mean()
        if it > T // 4: nd = normal_from_depth(cam, o["d"]); L = L + .05 * (o["a"][0].detach() - (o["n"] * nd).sum(-1) * o["a"][0].detach()).mean() + (100 if it < T // 2 else 300) * o["dist"].mean() * .1
        G.opt.zero_grad(set_to_none=True); L.backward(); G.opt.step()
        if it % 200 == 0 and it < .75 * T and it > 400: nd = G.relocate(ext)
        if it % 2000 == 0: print(scene, it, f"loss {L.item():.4f} relocated {nd} {time.time()-t0:.0f}s", flush=True)
    if T: torch.save({k: v.detach().cpu() for k, v in G.p.items()}, f"{OUT6}/{scene}_surfels.pt")
    m = fuse(G, V, x)
    o3d.io.write_triangle_mesh(f"{OUT6}/{scene}_mesh.ply", m); print("saved", scene, len(m.vertices), "vertices", len(m.triangles), "triangles", f"{time.time()-t0:.0f}s")


if __name__ == "__main__": main()
