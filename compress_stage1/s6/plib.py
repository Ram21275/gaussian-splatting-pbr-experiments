"""Camera-pose recovery through a fixed 3DGS map with the official rasterizer (which gives no camera gradients).
Camera model: estimated world-to-camera W = M @ W_gt, M = [R|t] a camera-frame perturbation. Rendering the scene transformed by
G = W_gt^-1 M W_gt with the ground-truth camera equals rendering the original scene with camera W, so gradients flow through the
splat means and rotations. View-dependent colour is evaluated (as convert_SHs_python does) with the estimated camera centre.
Translations are in units of the scene scale s = camera-rig radius (nerf_normalization radius = cameras_extent / 1.1)."""
import os, sys, math, json, time, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 's5'), os.path.join(H, '..', 's4'), os.path.join(H, '..', 's3')]
from alib import S1, read_raw, set_model, s1_cpu_images
import codec, torch
from fused_ssim import fused_ssim
POSE = f'{S1}/pose'; MAPS = ['dense', 'refine500', 'A4_minmax', 'A4_clipped']

def map_path(scene, m):
    return {'dense': f'{S1}/data/models/{scene}/point_cloud/iteration_30000/point_cloud.ply',
            'refine500': f'{S1}/runs/{scene}/B_0.1/ckpt_500/point_cloud.ply',
            'A4_minmax': f'{S1}/q4/{scene}/streams/minmax_nearest.gsap', 'A4_clipped': f'{S1}/q4/{scene}/streams/clip_nearest.gsap'}[m]

class Env:
    def __init__(self, scene):
        self.s1 = s1_cpu_images(); self.scene = scene
        self.args, self.g_dense, sc = self.s1.load_scene(scene)                      # dense pretrained map (iteration 30000)
        self.dense_ply = f'{self.s1.MODELS}/{scene}/point_cloud/iteration_30000/point_cloud.ply'
        self.tr, self.te = sc.getTrainCameras(), sc.getTestCameras(); self.scale = sc.cameras_extent / 1.1
        from gaussian_renderer import GaussianRasterizationSettings, GaussianRasterizer; self.GRS, self.GR = GaussianRasterizationSettings, GaussianRasterizer
    def load(self, m):
        """-> dict of fixed activated tensors + bytes of the file it came from"""
        if m == 'dense': g = self.g_dense; path = self.dense_ply
        else:
            path = map_path(self.scene, m)
            if path.endswith('.ply'): g = self.s1.GaussianModel(self.args.sh_degree); g.load_ply(path)
            else:
                raw, h = codec.decode(path); g = set_model(self.s1.GaussianModel(self.args.sh_degree), torch.tensor(raw, device='cuda'))
        g.active_sh_degree = g.max_sh_degree
        with torch.no_grad():
            d = dict(mu=g.get_xyz.detach().clone(), q=g.get_rotation.detach().clone(), s=g.get_scaling.detach().clone(),
                     op=g.get_opacity.detach().clone(), shs=g.get_features.detach().transpose(1, 2).reshape(-1, 3, 16).contiguous(),
                     K=int(g.get_xyz.shape[0]), bytes=os.path.getsize(path), path=path)
        if m != 'dense': del g
        torch.cuda.empty_cache(); return d

def so3(w):
    th = w.norm() + 1e-12; k = w / th; Kx = torch.zeros(3, 3, device=w.device, dtype=w.dtype)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=w.device, dtype=w.dtype) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx
def quat_of(R):
    """rotation matrix -> unit quaternion (w,x,y,z), differentiable (trace branch; R near any rotation via robust max branch)"""
    t = R[0, 0] + R[1, 1] + R[2, 2]; w = torch.sqrt(torch.clamp(1 + t, min=1e-8)) / 2
    return torch.stack([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
def qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b.unbind(1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)
def Wgt(cam): return cam.world_view_transform.T.double()                                    # world-to-camera 4x4
def make_M(R, t):
    M = torch.eye(4, device=R.device, dtype=R.dtype); M = M.clone(); M[:3, :3] = R; M[:3, 3] = t; return M

def render_pose(env, mp, cam, M):
    """render map mp seen by camera M @ W_gt (M float64 4x4, differentiable)"""
    from utils.sh_utils import eval_sh
    W0 = Wgt(cam); G = torch.linalg.inv(W0) @ M @ W0; Gf = G.float()
    mu = mp['mu'] @ Gf[:3, :3].T + Gf[:3, 3]; q = qmul(quat_of(G[:3, :3]).float(), mp['q'])
    W = M @ W0; C = (-W[:3, :3].T @ W[:3, 3]).float()
    d = mp['mu'] - C[None]; d = d / d.norm(dim=1, keepdim=True)
    col = (eval_sh(3, mp['shs'], d) + 0.5).clamp_min(0)
    rs = env.GRS(image_height=int(cam.image_height), image_width=int(cam.image_width), tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5),
                 bg=env.s1.BG, scale_modifier=1.0, viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform, sh_degree=3,
                 campos=cam.camera_center, prefiltered=False, debug=False, antialiasing=False)
    img, radii, _ = env.GR(raster_settings=rs)(means3D=mu, means2D=torch.zeros_like(mu, requires_grad=True), shs=None, colors_precomp=col,
                                               opacities=mp['op'], scales=mp['s'], rotations=q, cov3D_precomp=None)
    return img.clamp(0, 1)

def pose_err(M):
    """rotation error (deg) and camera-centre displacement (world units) of camera M @ W_gt vs W_gt"""
    R = M[:3, :3]; ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R)) - 1) / 2))))
    return ang, float(torch.norm(R.T @ M[:3, 3]))                                               # centre shift = |R^T t|

def offset(seed, rot_deg, trans_frac, scale):
    """camera-frame offset: rotation rot_deg about a random axis through the camera centre, centre moved trans_frac * scale"""
    r = np.random.default_rng(seed); a = r.normal(size=3); a /= np.linalg.norm(a); u = r.normal(size=3); u /= np.linalg.norm(u)
    R = so3(torch.tensor(a * math.radians(rot_deg), dtype=torch.float64, device='cuda'))
    c = torch.tensor(u * trans_frac * scale, dtype=torch.float64, device='cuda')               # desired centre displacement (camera frame)
    return make_M(R, -R @ c)                                                                     # centre of M@W0 moves by |R^T t| = |c|

def solve(env, mp, cam, target, M0, cfg):
    """Adam on a camera-frame increment exp(w, v) @ M0; v in scene-scale units. Returns final M (float64), trace."""
    w = torch.zeros(3, dtype=torch.float64, device='cuda', requires_grad=True); v = torch.zeros(3, dtype=torch.float64, device='cuda', requires_grad=True)
    opt = torch.optim.Adam([dict(params=[w], lr=cfg['lr_rot']), dict(params=[v], lr=cfg['lr_trans'])])
    N = cfg['iters']; base = [cfg['lr_rot'], cfg['lr_trans']]; tr = []
    for it in range(N):
        f = 0.1 ** (it / N)
        for gr, b in zip(opt.param_groups, base): gr['lr'] = b * f
        M = make_M(so3(w), v * env.scale) @ M0
        im = render_pose(env, mp, cam, M); tgt = target
        k = cfg.get('pyramid', 1) if it < N // 2 else 1
        if k > 1: im, tgt = torch.nn.functional.avg_pool2d(im[None], k)[0], torch.nn.functional.avg_pool2d(tgt[None], k)[0]
        loss = 0.8 * (im - tgt).abs().mean() + 0.2 * (1 - fused_ssim(im[None], tgt[None]))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % 50 == 0 or it == N - 1: tr.append(dict(it=it, loss=float(loss)))
    with torch.no_grad(): M = make_M(so3(w), v * env.scale) @ M0
    return M.detach(), tr
