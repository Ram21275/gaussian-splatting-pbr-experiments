"""fit.py <scene> --epochs E --out <dir>: fixed-geometry SH fit (protocol section 2). Training cameras only.
Writes <out>/A_star.npy (K,48 float32 stored coefficients), <out>/fit.json (config, loss curve, convergence flag, timing)."""
import sys, os, json, time, random, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's3'))
from alib import S1, read_raw, set_model, s1_cpu_images
import torch
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--epochs', type=int, required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--lr', type=float, default=2.5e-3); ap.add_argument('--decay', type=float, default=0.1)
ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
s1 = s1_cpu_images(); from gaussian_renderer import render
os.makedirs(a.out, exist_ok=True)
Aply = f'{S1}/runs/{a.scene}/A_0.1/point_cloud.ply'; raw0 = read_raw(Aply); K = raw0.shape[0]
args, g, sc = s1.load_scene(a.scene, ply=Aply); cams = sc.getTrainCameras(); BG = s1.BG
T = torch.load(f'{S1}/runs/{a.scene}/dense_train_renders.pt').cuda(); assert len(T) == len(cams)
set_model(g, torch.tensor(raw0, device='cuda'))
for n in ('_xyz', '_scaling', '_rotation', '_opacity'): getattr(g, n).requires_grad_(False)
dc, rest = g._features_dc, g._features_rest; dc.requires_grad_(True); rest.requires_grad_(True)
dc0, rest0 = dc.detach().clone(), rest.detach().clone()
geo0 = [getattr(g, n).detach().clone() for n in ('_xyz', '_scaling', '_rotation', '_opacity')]
opt = torch.optim.Adam([dict(params=[dc], lr=a.lr), dict(params=[rest], lr=a.lr / 20)], lr=0.0, eps=1e-15)
lr0 = [a.lr, a.lr / 20]; steps = a.epochs * len(cams)
def ridge(c): return a.lam * (((dc - dc0) ** 2).sum() + ((rest - rest0) ** 2).sum()) / (3 * c.image_height * c.image_width)
@torch.no_grad()
def full():
    d = 0.0
    for c, gt in zip(cams, T): d += ((render(c, g, s1.PIPE, BG)['render'] - gt.float()) ** 2).mean().item()
    return d / len(cams), ridge(cams[0]).item()
curve = []; d, r = full(); curve.append(dict(epoch=0, data=d, ridge=r, sec=0.0)); print(a.scene, 'epoch 0', d, r, flush=True)
torch.cuda.reset_peak_memory_stats(); el = 0.0; it = 0
for ep in range(1, a.epochs + 1):
    order = list(range(len(cams))); random.shuffle(order); t0 = time.time()
    for i in order:
        f = a.decay ** (it / steps)
        for gr, l in zip(opt.param_groups, lr0): gr['lr'] = l * f
        c = cams[i]; im = render(c, g, s1.PIPE, BG)['render']
        loss = ((im - T[i].float()) ** 2).mean() + ridge(c)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); it += 1
    torch.cuda.synchronize(); el += time.time() - t0
    d, r = full(); curve.append(dict(epoch=ep, data=d, ridge=r, sec=el)); print(a.scene, 'epoch', ep, f'{d:.6f}', f'{r:.2e}', f'{el:.0f}s', flush=True)
for n, x0 in zip(('_xyz', '_scaling', '_rotation', '_opacity'), geo0): assert torch.equal(getattr(g, n), x0)
Astar = torch.cat([dc.detach().transpose(1, 2).reshape(K, 3), rest.detach().transpose(1, 2).reshape(K, 45)], 1).cpu().numpy().astype(np.float32)
np.save(f'{a.out}/A_star.npy', Astar)
tot = curve[0]['data'] - curve[-1]['data']; k10 = max(1, round(0.1 * a.epochs)); last = curve[-1 - k10]['data'] - curve[-1]['data']
res = dict(config=vars(a), K=K, n_train=len(cams), steps=steps, curve=curve, data_start=curve[0]['data'], data_end=curve[-1]['data'],
           rel_reduction=tot / curve[0]['data'], last10pct_share_of_reduction=last / tot if tot > 0 else None,
           still_improving=bool(tot > 0 and last / tot > 0.01), ridge_end=curve[-1]['ridge'], ridge_share_of_loss_end=curve[-1]['ridge'] / (curve[-1]['data'] + curve[-1]['ridge']),
           coef_change_rms=float(np.sqrt(((Astar - read_raw(Aply)[:, 11:]) ** 2).mean())), fit_s=el, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
json.dump(res, open(f'{a.out}/fit.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'curve'}, indent=1))
