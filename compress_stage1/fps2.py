"""fps2.py: one controlled FPS pass, all models back to back, 2 repeats x 5 passes over the test cameras (1 warm-up pass each). Writes report/fps.csv."""
import json, os, torch, pandas as pd, s1
rows = []
for s in ['bicycle', 'garden', 'room']:
    ms = [('G', None)] + [(f'{k}_{f}', p) for f in (0.25, 0.1) for k, p in (('A', f'runs/{s}/A_{f}/point_cloud.ply'), ('B', f'runs/{s}/B_{f}/ckpt_5000/point_cloud.ply'))]
    for name, p in ms:
        a, g, sc = s1.load_scene(s, ply=p); te = sc.getTestCameras()
        f = [s1.fps(g, te, passes=5) for _ in range(2)]
        rows.append(dict(scene=s, model=name, n=g.get_xyz.shape[0], fps_1=f[0], fps_2=f[1], fps=max(f))); print(rows[-1], flush=True)
        del g, sc; torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv('report/fps.csv', index=False)
