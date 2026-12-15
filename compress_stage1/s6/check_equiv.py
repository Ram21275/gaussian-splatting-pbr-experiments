"""check_equiv.py <scene> <map>: render_pose(M) vs the official renderer with a camera actually placed at M @ W_gt (MiniCam).
Also M = I vs official render at the ground-truth camera. -> max abs pixel differences."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plib import *
from scene.cameras import MiniCam; from gaussian_renderer import render
scene, m = sys.argv[1], sys.argv[2]; env = Env(scene); mp = env.load(m)
g = env.g_dense if m == 'dense' else None
if g is None:
    g = env.s1.GaussianModel(3); p = map_path(scene, m)
    if p.endswith('.ply'): g.load_ply(p)
    else: raw, _ = codec.decode(p); g = set_model(g, torch.tensor(raw, device='cuda'))
g.active_sh_degree = 3; out = {}
with torch.no_grad():
    for i, cam in enumerate(env.te[:3]):
        for lvl, (rd, tf) in enumerate([(0, 0), (5, 0.05), (15, 0.15)]):
            M = offset(1000 + i * 10 + lvl, rd, tf, env.scale) if rd else torch.eye(4, dtype=torch.float64, device='cuda')
            a = render_pose(env, mp, cam, M)
            W = (M @ Wgt(cam)).float(); wv = W.T.contiguous(); fp = (wv[None] @ cam.projection_matrix[None])[0]
            mc = MiniCam(cam.image_width, cam.image_height, cam.FoVy, cam.FoVx, cam.znear, cam.zfar, wv, fp)
            b = render(mc, g, env.s1.PIPE, env.s1.BG)['render']
            out[f'{cam.image_name} rot{rd} tr{tf}'] = dict(maxdiff=float((a - b).abs().max()), meandiff=float((a - b).abs().mean()), err=pose_err(M))
print(json.dumps(out, indent=1))
