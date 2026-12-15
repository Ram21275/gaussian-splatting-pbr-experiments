"""pose_eval.py <scene> <map>: frozen setting / levels (pose/frozen.json, written by amendment A1) on all held-out views; starting
poses depend only on (scene, view, level), so every map gets the same photos and starts. Resumable JSONL pose/eval/<scene>_<map>.jsonl."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plib import *
from calib import LADDER, seed
scene, m = sys.argv[1], sys.argv[2]; F = json.load(open(f'{POSE}/frozen.json')); cfg = F['cfg']; levels = F['levels']
os.makedirs(f'{POSE}/eval', exist_ok=True); out = f'{POSE}/eval/{scene}_{m}.jsonl'
done = {(d['view'], d['level']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
env = Env(scene); mp = env.load(m); torch.cuda.reset_peak_memory_stats()
for l in levels:
    for v, cam in enumerate(env.te):
        if (v, l) in done: continue
        rd, tf = LADDER[l]; M0 = offset(seed(scene, 'eval', cam.image_name, l), rd, tf / 100, env.scale)
        tgt = cam.original_image[:3].cuda().clamp(0, 1)
        torch.cuda.synchronize(); t = time.time(); M, trace = solve(env, mp, cam, tgt, M0, cfg); torch.cuda.synchronize()
        r0, c0 = pose_err(M0); r1, c1 = pose_err(M); re, te = r1, 100 * c1 / env.scale
        rec = dict(scene=scene, map=m, view=v, cam=cam.image_name, level=l, rot_off=rd, trans_off_pct=tf, start_rot=r0, start_trans_pct=100 * c0 / env.scale,
                   rot_err=re, trans_err_pct=te, success=bool(re <= F['tau_rot_deg'] and te <= F['tau_trans_pct']), sec=time.time() - t,
                   loss_first=trace[0]['loss'], loss_last=trace[-1]['loss'], K=mp['K'], bytes=mp['bytes'], scale=env.scale,
                   peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
        open(out, 'a').write(json.dumps(rec) + '\n'); print(scene, m, l, v, f'{re:.3f}deg {te:.3f}% {"OK" if rec["success"] else "--"} {rec["sec"]:.1f}s', flush=True)
