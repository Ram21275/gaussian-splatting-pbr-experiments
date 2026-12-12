"""diagnose.py <scene> [--render]  (EXPLORATORY, development scenes only; never touches the ten reserved scenes)
Compares the saved leave-one-scene-out predicted correction (P - A) with the 5,000-step refinement target (B - A) per parameter
group, for the selected direct/iterative/flow models. Metrics per group: median correction size (target, prediction), size
ratio, global cosine, R^2 = 1 - sum|t-p|^2 / sum|t|^2 (>0: prediction ends closer to B than A was) and the fraction of splats
moved closer to B. With --render: renders A with ONE group replaced by (a) the best learned model's prediction and (b) the
5,000-step target, to see which groups help or hurt. Writes runs2/explore/diagnose_<scene>.json (+ renders under runs2/explore)."""
import sys, os, json, subprocess, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from grid import DEV, R2
import torch.nn.functional as F
s = sys.argv[1]; assert s in DEV, 'development scenes only'
render = '--render' in sys.argv
sel = json.load(open(f'{R2}/selected.json')); ch = sel['chosen']
A_ply = f'{S1}/runs/{s}/A_0.1/point_cloud.ply'; B_ply = f'{S1}/runs/{s}/B_0.1/ckpt_5000/point_cloud.ply'
A = torch.tensor(read_params(A_ply)); B = torch.tensor(read_params(B_ply))
GROUPS = dict(position=slice(0, 3), scale=slice(3, 6), rotation=slice(6, 10), opacity=slice(10, 11), color_dc=slice(11, 14), color_rest=slice(14, 59))
def qangle(q1, q2): return 2 * torch.acos((F.normalize(q1, dim=1) * F.normalize(q2, dim=1)).sum(1).abs().clamp(max=1))
def compare(P):
    rt, rp = encode_residual(A, B), encode_residual(A, P); out = {}
    for g, sl in GROUPS.items():
        if g == 'rotation':
            tt, pp, err = qangle(A[:, sl], B[:, sl]), qangle(A[:, sl], P[:, sl]), qangle(B[:, sl], P[:, sl])
            out[g] = dict(unit='rad', target_median=tt.median().item(), pred_median=pp.median().item(), size_ratio=(pp.median() / tt.median()).item(),
                          error_median=err.median().item(), frac_closer=(err < tt).float().mean().item(), R2=(1 - (err ** 2).sum() / (tt ** 2).sum()).item())
            continue
        t, p = rt[:, sl], rp[:, sl]; tn, pn = t.norm(dim=1), p.norm(dim=1)
        out[g] = dict(unit='local/scale' if g == 'position' else 'raw', target_median=tn.median().item(), pred_median=pn.median().item(),
                      size_ratio=(pn.median() / tn.median()).item(), cosine=((t * p).sum() / (t.norm() * p.norm() + 1e-12)).item(),
                      R2=(1 - ((t - p) ** 2).sum() / (t ** 2).sum()).item(), frac_closer=((t - p).norm(dim=1) < tn).float().mean().item())
    return out
res = dict(scene=s, label='EXPLORATORY (development only)', models={})
for fam in ('one1', 'iter2', 'iter4', 'flow'):
    tag = ch[fam]['tag'] if fam == 'flow' else fam; name = ch[fam]['name']
    P = torch.tensor(read_params(f'{R2}/loso_pred/{name}/{s}/{tag}/point_cloud.ply')); assert len(P) == len(A)
    res['models'][f'{fam}:{name}:{tag}'] = compare(P)
if render:
    best = ch[sel['best_simple']]; bname, btag = best['name'], sel['best_simple']
    P = torch.tensor(read_params(f'{R2}/loso_pred/{bname}/{s}/{btag}/point_cloud.ply'))
    plys = []
    for g, sl in GROUPS.items():
        for src, X in (('pred', P), ('target', B)):
            M = A.clone(); M[:, sl] = X[:, sl]; o = f'{R2}/explore/{s}/only_{src}_{g}/point_cloud.ply'
            if not os.path.exists(o): os.makedirs(os.path.dirname(o), exist_ok=True); write_like(A_ply, o, M.numpy())
            plys.append(o)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval2.py'), s] + plys, check=True)
    base = json.load(open(f'{S1}/runs/{s}/eval_0.1.json')); a_p, b_p = base['A']['psnr'], base['B5000']['psnr']
    res['render'] = dict(model=f'{bname}:{btag}', A_psnr=a_p, B5000_psnr=b_p, full_pred_psnr=json.load(open(f'{R2}/loso_pred/{bname}/{s}/{btag}/eval.json'))['psnr'],
                         only={os.path.basename(os.path.dirname(p)): json.load(open(os.path.join(os.path.dirname(p), 'eval.json')))['psnr'] - a_p for p in plys})
dump(f'{R2}/explore/diagnose_{s}.json', res); print(json.dumps(res, indent=1))
