"""Stage 1: dense baseline, NanoGS merge, fixed-count refinement, evaluation. See protocol.md.
python s1.py base <scene>            G_N: count, test metrics, FPS, camera split, crop choice, cached G_N train renders
python s1.py merge <scene> <frac>    A_K via official NanoGS, exact K = round(frac*N)
python s1.py refine <scene> <frac>   B_K: 5000 fixed-count updates against G_N train renders, ckpts 0/500/2000/5000
python s1.py eval <scene> <frac>     test metrics / FPS / bytes for A_K and every B_K checkpoint
"""
import sys, os, json, time, math, random
S1 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{S1}/third_party/gs_official')
import numpy as np, torch
from argparse import Namespace
from plyfile import PlyData
from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.image_utils import psnr
from lpipsPyTorch.modules.lpips import LPIPS
from fused_ssim import fused_ssim

DATA, MODELS, OUT = f'{S1}/data/360_v2', f'{S1}/data/models', f'{S1}/runs'
CKPTS = (0, 500, 2000, 5000); STEPS = 5000
PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
BG = None

def cfg(scene):
    """model args from the pretrained model's cfg_args, with eval split on and paths pointing at our copies"""
    a = eval(open(f'{MODELS}/{scene}/cfg_args').read())
    a.source_path = f'{DATA}/{scene}'; a.model_path = f'{MODELS}/{scene}'; a.eval = True; a.data_device = 'cuda'
    a.train_test_exp = False; a.depths = ''
    return a

def load_scene(scene, ply=None):
    global BG
    a = cfg(scene); g = GaussianModel(a.sh_degree)
    sc = Scene(a, g, load_iteration=30000, shuffle=False)
    if ply: g.load_ply(ply)
    BG = torch.tensor([1., 1, 1] if a.white_background else [0., 0, 0], device='cuda')
    return a, g, sc

def count_ply(p): return PlyData.read(p)['vertex'].count

@torch.no_grad()
def rend(g, cam): return render(cam, g, PIPE, BG)['render'].clamp(0, 1)

_lp = None
@torch.no_grad()
def metrics(g, cams, ref=None):
    """mean PSNR and LPIPS-VGG vs photos; mean PSNR vs reference renders (list) if given"""
    global _lp
    if _lp is None: _lp = LPIPS('vgg', '0.1').cuda().eval()
    P, L, R, per = [], [], [], []
    for i, c in enumerate(cams):
        im = rend(g, c); gt = c.original_image[:3].cuda().clamp(0, 1)
        p = psnr(im[None], gt[None]).item(); l = _lp(im[None], gt[None]).item(); P.append(p); L.append(l)
        if ref is not None: R.append(psnr(im[None], ref[i].cuda().float()[None]).item())
        per.append(dict(cam=c.image_name, psnr=p, lpips=l))
    return dict(psnr=float(np.mean(P)), lpips=float(np.mean(L)), psnr_vs_dense=float(np.mean(R)) if R else None), per

@torch.no_grad()
def fps(g, cams, passes=3):
    for c in cams: rend(g, c)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(passes):
        for c in cams: rend(g, c)
    torch.cuda.synchronize(); return passes * len(cams) / (time.time() - t)

def crops(cams):
    """fixed before any merge/refine: two test cameras, fine-detail and ordinary 200x200 windows from the photo"""
    out = []
    for pos in (0, len(cams) // 2):
        im = cams[pos].original_image[:3].mean(0).cpu().numpy(); gy, gx = np.gradient(im); m = np.hypot(gx, gy)
        H, W = m.shape; s = 200; st = 50; ys = range(0, H - s, st); xs = range(0, W - s, st)
        v = np.array([[m[y:y + s, x:x + s].mean() for x in xs] for y in ys]); flat = v.ravel()
        fine = np.unravel_index(np.argmax(v), v.shape); med = np.unravel_index(np.argmin(abs(v - np.median(flat))), v.shape)
        for kind, (iy, ix) in (('fine', fine), ('ordinary', med)):
            out.append(dict(cam=cams[pos].image_name, pos=pos, kind=kind, y=ys[iy], x=xs[ix], size=s))
    return out

def dump(p, d): os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(d, open(p, 'w'), indent=1)

def base(scene):
    a, g, sc = load_scene(scene); tr, te = sc.getTrainCameras(), sc.getTestCameras(); N = g.get_xyz.shape[0]
    ply = f'{MODELS}/{scene}/point_cloud/iteration_30000/point_cloud.ply'
    assert count_ply(ply) == N
    m, per = metrics(g, te); f = fps(g, te)
    dump(f'{OUT}/{scene}/split.json', dict(images=a.images, resolution=a.resolution, white_background=a.white_background,
         train=[c.image_name for c in tr], test=[c.image_name for c in te], extent=sc.cameras_extent,
         wh=[te[0].image_width, te[0].image_height]))
    dump(f'{OUT}/{scene}/crops.json', crops(te))
    torch.cuda.synchronize(); t_l = time.time(); _g = GaussianModel(a.sh_degree); _g.load_ply(ply); torch.cuda.synchronize(); dense_load_s = time.time() - t_l; del _g   # dense PLY -> GPU
    torch.cuda.synchronize(); t_r = time.time()
    T = torch.stack([rend(g, c).half().cpu() for c in tr]); torch.cuda.synchronize(); dense_render_s = time.time() - t_r   # refinement targets
    torch.save(T, f'{OUT}/{scene}/dense_train_renders.pt')
    R = torch.stack([rend(g, c).half().cpu() for c in te]); torch.save(R, f'{OUT}/{scene}/dense_test_renders.pt')
    dump(f'{OUT}/{scene}/G.json', dict(model='G_N', N=N, **m, fps=f, bytes=os.path.getsize(ply), dense_render_s=dense_render_s, dense_load_s=dense_load_s, n_train=len(tr), per_cam=per))
    print(scene, 'N', N, m, 'fps', round(f, 1))

def K_of(scene, frac):
    N = json.load(open(f'{OUT}/{scene}/G.json'))['N']; return N, int(round(frac * N))

def merge(scene, frac):
    from nanogs.simplification import simplify
    from nanogs.utils.params import RunParams, CostParams
    N, K = K_of(scene, frac); src = f'{MODELS}/{scene}/point_cloud/iteration_30000/point_cloud.ply'
    out = f'{OUT}/{scene}/A_{frac}/point_cloud.ply'; os.makedirs(os.path.dirname(out), exist_ok=True)
    ratio = (K - 0.5) / N; assert math.ceil(N * ratio) == K
    rp = RunParams(ratio=ratio, merge_cap=0.5, k=16, opacity_threshold=0.1); cp = CostParams(lam_geo=1.0, lam_sh=1.0)
    t = time.time(); simplify(src, out, rp, cp); dt = time.time() - t
    n = count_ply(out); v = PlyData.read(out)['vertex'].data
    finite = bool(all(np.isfinite(v[k]).all() for k in v.dtype.names))
    dump(f'{OUT}/{scene}/A_{frac}/merge.json', dict(N=N, K_target=K, K_actual=n, ratio_passed=ratio, finite=finite, sec=dt,
         nanogs='saliteta/NanoGS cc64a752b5def8d17f9992216bfbb9e533f8364f', settings=dict(k=16, merge_cap=0.5, opacity_threshold=0.1, lam_geo=1.0, lam_sh=1.0), device='CPU'))
    print(scene, frac, 'target', K, 'actual', n, 'finite', finite, f'{dt:.0f}s')

def refine(scene, frac):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    A = f'{OUT}/{scene}/A_{frac}/point_cloud.ply'; K = count_ply(A)
    a, g, sc = load_scene(scene, ply=A); tr = sc.getTrainCameras(); assert g.get_xyz.shape[0] == K
    torch.cuda.synchronize(); t_l = time.time(); g.load_ply(A); torch.cuda.synchronize(); A_load_s = time.time() - t_l   # merged PLY -> GPU (timed reload)
    g.active_sh_degree = g.max_sh_degree; g.spatial_lr_scale = sc.cameras_extent
    g._exposure = torch.nn.Parameter(torch.eye(3, 4, device='cuda')[None])   # official setup expects it; never stepped
    op = Namespace(percent_dense=0.01, position_lr_init=1.6e-4, position_lr_final=1.6e-6, position_lr_delay_mult=0.01, position_lr_max_steps=STEPS,
                   feature_lr=0.0025, opacity_lr=0.025, scaling_lr=0.005, rotation_lr=0.001, exposure_lr_init=0.01, exposure_lr_final=0.001,
                   exposure_lr_delay_steps=0, exposure_lr_delay_mult=0.0, optimizer_type='default', iterations=STEPS)
    g.training_setup(op)
    T = torch.load(f'{OUT}/{scene}/dense_train_renders.pt').cuda()
    d = f'{OUT}/{scene}/B_{frac}'; log = dict(K=K, steps=STEPS, ckpt={}, counts={}, export_s={})
    def save(it):
        p = f'{d}/ckpt_{it}/point_cloud.ply'; t_e = time.time(); g.save_ply(p); log['export_s'][it] = time.time() - t_e; n = count_ply(p); assert n == K == g.get_xyz.shape[0], (n, K); log['counts'][it] = n
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); save(0); el = 0.; order = []
    for it in range(1, STEPS + 1):
        t0 = time.time()
        for gr in g.optimizer.param_groups:
            if gr['name'] == 'xyz': gr['lr'] = g.xyz_scheduler_args(it)
        if not order: order = list(range(len(tr))); random.shuffle(order)
        i = order.pop(); im = render(tr[i], g, PIPE, BG)['render']; gt = T[i].float()
        loss = 0.8 * (im - gt).abs().mean() + 0.2 * (1 - fused_ssim(im[None], gt[None]))
        loss.backward(); g.optimizer.step(); g.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); el += time.time() - t0
        if it in CKPTS:
            log['ckpt'][it] = dict(sec=el, loss=loss.item()); save(it); print(scene, frac, it, f'{el:.0f}s', round(loss.item(), 4))
    log['peak_mem_GB'] = torch.cuda.max_memory_allocated() / 1e9; log['A_load_s'] = A_load_s; dump(f'{d}/refine.json', log)

def evaluate(scene, frac):
    R = torch.load(f'{OUT}/{scene}/dense_test_renders.pt'); res = {}
    for name, p in [('A', f'{OUT}/{scene}/A_{frac}/point_cloud.ply')] + [(f'B{it}', f'{OUT}/{scene}/B_{frac}/ckpt_{it}/point_cloud.ply') for it in CKPTS]:
        a, g, sc = load_scene(scene, ply=p); te = sc.getTestCameras(); n = g.get_xyz.shape[0]; assert n == count_ply(p)
        m, per = metrics(g, te, R); res[name] = dict(n=n, **m, fps=fps(g, te), bytes=os.path.getsize(p), per_cam=per)
        print(scene, frac, name, n, {k: round(v, 4) for k, v in m.items()}); del g, sc; torch.cuda.empty_cache()
    dump(f'{OUT}/{scene}/eval_{frac}.json', res)

if __name__ == '__main__':
    cmd, scene = sys.argv[1:3]; frac = float(sys.argv[3]) if len(sys.argv) > 3 else None
    dict(base=lambda: base(scene), merge=lambda: merge(scene, frac), refine=lambda: refine(scene, frac), eval=lambda: evaluate(scene, frac))[cmd]()
