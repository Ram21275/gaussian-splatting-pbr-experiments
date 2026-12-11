"""Phase 6 reference integrator: Lambert + GGX on the reference mesh with ray-traced shadows and interreflections."""
import sys, os, json, math, time; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
import numpy as np, torch, pyexr, cv2, open3d as o3d
import torch.nn.functional as F
import nvdiffrast.torch as dr
from PIL import Image
from scene.light import linear_to_srgb as official_srgb
from geom6 import Cam, Surfels, OUT6, RAW, SCORE, normal_from_depth

TF = torch.tensor([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=torch.float32, device="cuda")      # GAINS native orientation
srgb2lin = lambda x: torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055).clamp_min(0) ** 2.4)


def read_env(path):
    x = pyexr.open(path).get()[:, :, :3] if path.endswith(".exr") else cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., ::-1]
    x = np.ascontiguousarray(x).astype(np.float32)
    if x.shape[0] > 512: x = cv2.resize(x, (1024, 512), interpolation=cv2.INTER_AREA)
    return x


class Env:
    """Lat-long light. kind 'linear' = HDR radiance, 'official' = GAINS encoding (clip at 1, sRGB curve)."""
    def __init__(s, img, kind="linear"):
        if kind == "official": img = np.clip(official_srgb(np.clip(img, 0, 1)), .001, .999).astype(np.float32)
        s.t = torch.from_numpy(np.ascontiguousarray(img)).float().cuda()[None]; H, W = img.shape[:2]; s.H, s.W = H, W
        th = (torch.arange(H, device="cuda") + .5) / H * math.pi; s.sin = torch.sin(th); q = F.pad(s.t[0].mean(-1)[None, None], (1, 1, 0, 0), mode="circular"); q = F.max_pool2d(F.pad(q, (0, 0, 1, 1), mode="replicate"), 3, 1)[0, 0]      # neighbourhood maximum: covers bilinear lookups next to a bright texel
        p = (q + 1e-4) * s.sin[:, None]; s.p = (p / p.sum()).reshape(-1); s.cdf = s.p.double().cumsum(0)
    def __call__(s, d):
        l = F.normalize(d, dim=-1) @ TF.T; uv = torch.stack([torch.atan2(l[..., 0], -l[..., 2]) / (2 * math.pi) + .5, torch.acos(l[..., 1].clamp(-1, 1)) / math.pi], -1)
        return dr.texture(s.t, uv.reshape(1, 1, -1, 2).contiguous(), filter_mode="linear").reshape(*d.shape[:-1], 3)
    def sample(s, shape):
        i = torch.searchsorted(s.cdf, torch.rand(shape, device="cuda", dtype=torch.double) * s.cdf[-1]).clamp_max(len(s.p) - 1); y, x = i // s.W, i % s.W
        u = (x + torch.rand(shape, device="cuda")) / s.W; v = (y + torch.rand(shape, device="cuda")) / s.H; ph = (u - .5) * 2 * math.pi; th = v * math.pi
        return torch.stack([torch.sin(th) * torch.sin(ph), torch.cos(th), -torch.sin(th) * torch.cos(ph)], -1).float() @ TF
    def pdf(s, d):
        l = F.normalize(d, dim=-1) @ TF.T; x = ((torch.atan2(l[..., 0], -l[..., 2]) / (2 * math.pi) + .5) * s.W).long().clamp(0, s.W - 1); th = torch.acos(l[..., 1].clamp(-1, 1)); y = (th / math.pi * s.H).long().clamp(0, s.H - 1)
        return s.p[y * s.W + x] * s.W * s.H / (2 * math.pi ** 2 * torch.sin(th).clamp_min(1e-4))


class Mesh:
    def __init__(s, path):
        m = o3d.t.io.read_triangle_mesh(path); s.rc = o3d.t.geometry.RaycastingScene(nthreads=20); s.rc.add_triangles(m)
        s.v = torch.from_numpy(m.vertex.positions.numpy()).float().cuda(); s.f = torch.from_numpy(m.triangle.indices.numpy()).long().cuda(); s.n = F.normalize(torch.from_numpy(m.vertex.normals.numpy()).float().cuda(), dim=-1)
    def rays(s, o, d): return o3d.core.Tensor(torch.cat([o, d], -1).reshape(-1, 6).cpu().numpy())
    def occluded(s, o, d): return torch.from_numpy(s.rc.test_occlusions(s.rays(o, d)).numpy()).cuda().view(o.shape[:-1])
    def hit(s, o, d):
        r = s.rc.cast_rays(s.rays(o, d)); g = lambda k: torch.from_numpy(r[k].numpy()).cuda(); t = g("t_hit"); f = g("primitive_ids").long(); uv = g("primitive_uvs"); ok = torch.isfinite(t); f = torch.where(ok, f, 0)
        w = torch.stack([1 - uv.sum(-1), uv[:, 0], uv[:, 1]], -1); sh = o.shape[:-1]; return t.view(sh), ok.view(sh), s.f[f].view(*sh, 3), w.view(*sh, 3)


def frame(n):
    a = torch.where(n[..., 2:3].abs() < .9, torch.tensor([0., 0., 1.], device="cuda").expand_as(n), torch.tensor([1., 0., 0.], device="cuda").expand_as(n)); t = F.normalize(torch.linalg.cross(a, n), dim=-1); return t, torch.linalg.cross(n, t)


def to_world(l, n): t, b = frame(n); return l[..., :1] * t[..., None, :] + l[..., 1:2] * b[..., None, :] + l[..., 2:3] * n[..., None, :]


def cos_dirs(n, k):
    u, v = (torch.rand(len(n), k, device="cuda") for _ in range(2)); u = (torch.arange(k, device="cuda") + u) / k; r = u.sqrt(); p = 2 * math.pi * v
    return to_world(torch.stack([r * torch.cos(p), r * torch.sin(p), (1 - u).clamp_min(0).sqrt()], -1), n)


def alpha_of(rough): return rough.clamp(.05, 1) ** 2
def D_ggx(nh, a): return a ** 2 / (math.pi * ((nh ** 2) * (a ** 2 - 1) + 1) ** 2).clamp_min(1e-12)


def ggx_dirs(n, v, rough, k):
    a = alpha_of(rough); u, w = (torch.rand(len(n), k, device="cuda") for _ in range(2)); u = (torch.arange(k, device="cuda") + u) / k; c = ((1 - u) / (1 + (a ** 2 - 1) * u)).clamp(0, 1).sqrt(); s = (1 - c ** 2).clamp_min(0).sqrt(); p = 2 * math.pi * w
    h = to_world(torch.stack([s * torch.cos(p), s * torch.sin(p), c], -1), n); return F.normalize(2 * (h * v[:, None]).sum(-1, keepdim=True) * h - v[:, None], dim=-1)


def ggx_pdf(n, v, rough, d):
    h = F.normalize(d + v[:, None], dim=-1); nh = (h * n[:, None]).sum(-1).clamp(0, 1); return D_ggx(nh, alpha_of(rough)) * nh / (4 * (h * v[:, None]).sum(-1).abs()).clamp_min(1e-5)


def brdf_cos(n, v, d, alb, rough, metal, f0=.04):
    """BRDF times cosine: diffuse albedo (1 - metal) / pi + GGX with height-correlated Smith masking."""
    nl = (n[:, None] * d).sum(-1); nv = (n * v).sum(-1, keepdim=True).clamp_min(1e-3); a = alpha_of(rough); h = F.normalize(d + v[:, None], dim=-1); nh = (n[:, None] * h).sum(-1).clamp(0, 1); vh = (v[:, None] * h).sum(-1).clamp(0, 1); L = nl.clamp_min(0)
    G = .5 / (L * (nv ** 2 * (1 - a ** 2) + a ** 2).sqrt() + nv * (L ** 2 * (1 - a ** 2) + a ** 2).sqrt()).clamp_min(1e-6); F0 = (f0 * (1 - metal) + metal * alb)[:, None]
    return ((alb * (1 - metal))[:, None] / math.pi + (F0 + (1 - F0) * ((1 - vh) ** 5)[..., None]) * (D_ggx(nh, a) * G)[..., None]) * L[..., None]


class Bake:
    """Per-vertex outgoing diffuse radiance on the mesh under each light, with shadows and two further bounces."""
    def __init__(s, mesh, scene, surf, cams):
        s.m = mesh; s.eps = 2e-3 * float((mesh.v.max(0).values - mesh.v.min(0).values).norm()); A = torch.zeros_like(mesh.v); W = torch.zeros(len(A), 1, device="cuda")
        for i, cam in cams:                                  # ground-truth albedo seen from non-score test views
            a = srgb2lin(torch.tensor(np.array(Image.open(f"{RAW}/{scene}/test/{i:03d}_albedo.png").convert("RGB")), device="cuda").float() / 255); q = mesh.v @ cam.V[:3, :3] + cam.V[3, :3]; x, y = q[:, 0] / q[:, 2] * cam.f + cam.W / 2 - .5, q[:, 1] / q[:, 2] * cam.f + cam.H / 2 - .5
            d = cam.c - mesh.v; r = d.norm(dim=-1, keepdim=True); d = d / r; c = (d * mesh.n).sum(-1); vis = (c > .2) & ~mesh.occluded(mesh.v + s.eps * mesh.n, d); u, w = x.round().long().clamp(0, cam.W - 1), y.round().long().clamp(0, cam.H - 1); wt = (vis * c)[:, None]; A += wt * a[w, u]; W += wt
        s.alb = torch.where(W > 0, A / W.clamp_min(1e-6), A.sum(0) / W.sum()); s.seen = float((W > 0).float().mean())
    @torch.no_grad()
    def run(s, envs, k=128, bounces=2, chunk=20000):
        n, m = len(s.m.v), s.m; E = {l: torch.zeros(n, 3, device="cuda") for l in envs}; H = []
        for a in range(0, n, chunk):
            N = m.n[a:a + chunk]; d = cos_dirs(N, k); o = (m.v[a:a + chunk] + s.eps * N)[:, None].expand_as(d); t, ok, vi, w = m.hit(o, d); H.append((ok.cpu(), vi.int().cpu(), w.half().cpu()))
            for l, e in envs.items(): E[l][a:a + chunk] = (e(d) * (~ok)[..., None]).mean(1)      # cosine sampling: mean radiance = irradiance / pi
        out = {}
        for l in envs:
            B = E[l] * s.alb
            for _ in range(bounces):
                I = torch.cat([((B[vi.cuda().long()] * w.cuda().float()[..., None]).sum(-2) * ok.cuda()[..., None]).mean(1) for ok, vi, w in H]); B = (E[l] + I) * s.alb
            out[l] = B
        return out


@torch.no_grad()
def integrate(mesh, x, v, normals, mats, samplers, envs, baked, eps, ng, k=(288, 288, 192), chunk=1000, f0=.04):
    """Colours for every (normal set, material set, light, transport level 0/1/2). Directions are shared, weighted by the balance heuristic.
    normals {name:(N,3)}, mats {name:(alb,rough,metal)}; returns {(normal, material, light, level): (N,3)}."""
    out = {(a, b, l, t): [] for a in normals for b in mats for l in envs for t in range(3)}; kc, ke, kg = k
    for s in range(0, len(x), chunk):
        q = slice(s, s + chunk); X, Vd, Ng = x[q], v[q], ng[q]; nn = {a: n[q] for a, n in normals.items()}; mm = {b: tuple(z[q] for z in m) for b, m in mats.items()}
        D = [cos_dirs(n, kc) for n in nn.values()] + [e.sample((len(X), ke)) for e in samplers] + [ggx_dirs(n, Vd, m[1], kg) for n in nn.values() for m in mm.values()]; d = torch.cat(D, 1)
        pdf = sum(kc * (d * n[:, None]).sum(-1).clamp_min(0) / math.pi for n in nn.values()) + sum(ke * e.pdf(d) for e in samplers) + sum(kg * ggx_pdf(n, Vd, m[1], d) for n in nn.values() for m in mm.values())
        o = (X + eps * Ng)[:, None].expand_as(d); t, ok, vi, w = mesh.hit(o, d); iw = (1 / pdf.clamp_min(1e-6))[..., None]; Li = {l: e(d) for l, e in envs.items()}; S = {l: (baked[l][vi] * w[..., None]).sum(-2) * ok[..., None] for l in envs}
        for a, n in nn.items():
            for b, m in mm.items():
                f = brdf_cos(n, Vd, d, *m, f0=f0) * iw
                for l in envs: free = f * Li[l]; vis = (free * (~ok)[..., None]).sum(1); out[a, b, l, 0].append(free.sum(1)); out[a, b, l, 1].append(vis); out[a, b, l, 2].append(vis + (f * S[l]).sum(1))
    return {k_: torch.cat(z) for k_, z in out.items()}
