"""report.py: per-scene CSV, curve table, decision check, comparison crops. Writes report/results.csv, report/curve.csv, report/tables.md, report/crops_<scene>.png"""
import os, sys, json, numpy as np, pandas as pd
S1 = os.path.dirname(os.path.abspath(__file__)); os.chdir(S1); OUT = 'runs'; os.makedirs('report', exist_ok=True)
SC, FR = ['bicycle', 'garden', 'room'], [0.25, 0.1]
rows, curve = [], []
for s in SC:
    G = json.load(open(f'{OUT}/{s}/G.json'))
    for f in FR:
        m = json.load(open(f'{OUT}/{s}/A_{f}/merge.json')); r = json.load(open(f'{OUT}/{s}/B_{f}/refine.json')); e = json.load(open(f'{OUT}/{s}/eval_{f}.json'))
        A, B = e['A'], e['B5000']
        rows.append(dict(scene=s, budget=f, N=G['N'], K_target=m['K_target'], K_actual=m['K_actual'], counts_ok=all(int(v) == m['K_actual'] for v in r['counts'].values()) and all(e[k]['n'] == m['K_actual'] for k in e),
            psnr_G=G['psnr'], psnr_A=A['psnr'], psnr_B=B['psnr'], lpips_G=G['lpips'], lpips_A=A['lpips'], lpips_B=B['lpips'],
            gain_psnr=B['psnr'] - A['psnr'], gain_lpips=A['lpips'] - B['lpips'], gap_psnr_G_minus_B=G['psnr'] - B['psnr'], gap_lpips_B_minus_G=B['lpips'] - G['lpips'],
            psnr_vs_dense_A=A['psnr_vs_dense'], psnr_vs_dense_B=B['psnr_vs_dense'],
            merge_s=m['sec'], refine_s=r['ckpt']['5000']['sec'], peak_mem_GB=r['peak_mem_GB'],
            bytes_G=G['bytes'], bytes_A=A['bytes'], bytes_B=B['bytes'], fps_G=G['fps'], fps_A=A['fps'], fps_B=B['fps'],
            late_gain_2000_5000=B['psnr'] - e['B2000']['psnr'], roundtrip_B0_minus_A=e['B0']['psnr'] - A['psnr']))
        for it in (0, 500, 2000, 5000):
            b = e[f'B{it}']; curve.append(dict(scene=s, budget=f, step=it, sec=r['ckpt'][str(it)]['sec'] if it else 0.0, psnr=b['psnr'], lpips=b['lpips'], psnr_vs_dense=b['psnr_vs_dense']))
R = pd.DataFrame(rows); C = pd.DataFrame(curve); R.to_csv('report/results.csv', index=False); C.to_csv('report/curve.csv', index=False)
o = []
o.append('## Per scene (held-out photos; gains positive = better)\n')
t = R[['scene', 'budget', 'N', 'K_target', 'K_actual', 'psnr_G', 'psnr_A', 'psnr_B', 'gain_psnr', 'gap_psnr_G_minus_B', 'lpips_G', 'lpips_A', 'lpips_B', 'gain_lpips', 'gap_lpips_B_minus_G']].copy()
o.append(t.round(4).to_markdown(index=False))
o.append('\n## Cost\n')
o.append(R[['scene', 'budget', 'merge_s', 'refine_s', 'peak_mem_GB', 'bytes_G', 'bytes_A', 'bytes_B', 'fps_G', 'fps_A', 'fps_B', 'counts_ok', 'roundtrip_B0_minus_A', 'late_gain_2000_5000']].round(3).to_markdown(index=False))
o.append('\n## Quality vs refinement time (test PSNR / LPIPS at each checkpoint)\n')
o.append(C.round(4).to_markdown(index=False))
o.append('\n## Averages over the three scenes (reported after per-scene values)\n')
o.append(R.groupby('budget')[['psnr_G', 'psnr_A', 'psnr_B', 'gain_psnr', 'lpips_G', 'lpips_A', 'lpips_B', 'gain_lpips', 'merge_s', 'refine_s']].mean().round(4).to_markdown())
o.append('\n## Decision check (>=2 of 3 scenes with gain_psnr >= 0.5 dB AND gain_lpips >= 0.01, same budget)\n')
for f in FR:
    r = R[R.budget == f]; ok = r[(r.gain_psnr >= 0.5) & (r.gain_lpips >= 0.01)]
    o.append(f"- budget {f}: {len(ok)}/3 scenes pass ({', '.join(ok.scene) or 'none'}); flagged still improving (>0.1 dB from 2000 to 5000): {', '.join(r[r.late_gain_2000_5000 > 0.1].scene) or 'none'}")
open('report/tables.md', 'w').write('\n'.join(o) + '\n'); print('\n'.join(o))

if '--crops' in sys.argv:
    import torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import s1
    for s in SC:
        cr = json.load(open(f'{OUT}/{s}/crops.json')); cams = sorted({c['cam'] for c in cr})
        cols = [('photo', None), ('dense G_N', 'G')] + [(f'{lab} {int(f*100)}%', p) for f in FR for lab, p in (('merge A', f'{OUT}/{s}/A_{f}/point_cloud.ply'), ('refined B', f'{OUT}/{s}/B_{f}/ckpt_5000/point_cloud.ply'))]
        ims = {}
        for lab, p in cols:
            if p is None: continue
            a, g, sc = s1.load_scene(s, ply=None if p == 'G' else p); te = {c.image_name: c for c in sc.getTestCameras()}
            for cam in cams:
                ims[(lab, cam)] = s1.rend(g, te[cam]).permute(1, 2, 0).cpu().numpy()
                ims[('photo', cam)] = te[cam].original_image[:3].permute(1, 2, 0).cpu().numpy()
            del g, sc; torch.cuda.empty_cache()
        fig, ax = plt.subplots(len(cr), len(cols), figsize=(2.6 * len(cols), 2.7 * len(cr)))
        for i, c in enumerate(cr):
            for j, (lab, _) in enumerate(cols):
                im = ims[(lab, c['cam'])][c['y']:c['y'] + c['size'], c['x']:c['x'] + c['size']]; ax[i, j].imshow(np.clip(im, 0, 1)); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
                if i == 0: ax[i, j].set_title(lab, fontsize=10)
                if j == 0: ax[i, j].set_ylabel(f"{c['cam']}\n{c['kind']} ({c['x']},{c['y']})", fontsize=8)
        fig.suptitle(f'{s}: held-out crops (cameras and windows fixed from photos before refinement)', fontsize=11); plt.tight_layout(); plt.savefig(f'report/crops_{s}.png', dpi=90); plt.close()
        print('crops', s)
