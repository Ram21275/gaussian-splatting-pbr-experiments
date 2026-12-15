"""calib.py <scene>: dense map, 6 training views: offset ladder x candidate settings with real photos, plus the synthetic check.
Resumable: one JSON line per trial in pose/calib/<scene>.jsonl."""
import sys, os, json, time, zlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plib import *
LADDER = [(1, 1), (2.5, 2.5), (5, 5), (10, 10), (15, 15), (20, 20), (30, 30)]
CFGS = {'c1': dict(lr_rot=2e-3, lr_trans=2e-3, iters=300, pyramid=1), 'c2': dict(lr_rot=2e-3, lr_trans=2e-3, iters=300, pyramid=4),
        'c3': dict(lr_rot=5e-3, lr_trans=5e-3, iters=300, pyramid=4)}
def seed(*k): return zlib.crc32(json.dumps(k).encode())
if __name__ == '__main__':
    scene = sys.argv[1]; os.makedirs(f'{POSE}/calib', exist_ok=True); out = f'{POSE}/calib/{scene}.jsonl'
    done = set()
    if os.path.exists(out): done = {(d['kind'], d['cfg'], d['view'], d['level']) for d in map(json.loads, open(out))}
    env = Env(scene); mp = env.load('dense'); n = len(env.tr); views = [int(round(x)) for x in np.linspace(0, n - 1, 6)]
    jobs = [('photo', c, v, l) for c in CFGS for l in range(len(LADDER)) for v in views] + [('synthetic', 'c1', v, l) for l in (1, 3) for v in views]
    for kind, c, v, l in jobs:
        if (kind, c, v, l) in done: continue
        cam = env.tr[v]; rd, tf = LADDER[l]; M0 = offset(seed(scene, 'calib', v, l), rd, tf / 100, env.scale)
        with torch.no_grad():
            tgt = cam.original_image[:3].cuda().clamp(0, 1) if kind == 'photo' else render_pose(env, mp, cam, torch.eye(4, dtype=torch.float64, device='cuda'))
        torch.cuda.synchronize(); t = time.time(); M, trace = solve(env, mp, cam, tgt, M0, CFGS[c]); torch.cuda.synchronize()
        r0, c0 = pose_err(M0); r1, c1_ = pose_err(M)
        rec = dict(kind=kind, cfg=c, view=v, cam=cam.image_name, level=l, rot_off=rd, trans_off_pct=tf, start_rot=r0, start_trans_pct=100 * c0 / env.scale,
                   rot_err=r1, trans_err_pct=100 * c1_ / env.scale, sec=time.time() - t, loss_first=trace[0]['loss'], loss_last=trace[-1]['loss'], scale=env.scale)
        open(out, 'a').write(json.dumps(rec) + '\n'); print(scene, kind, c, v, l, f'{r1:.3f}deg {100*c1_/env.scale:.3f}% {rec["sec"]:.1f}s', flush=True)
