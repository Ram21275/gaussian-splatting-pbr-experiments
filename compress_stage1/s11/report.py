"""report.py : per_view.csv, per_scene.csv and the numbers used in decision.md."""
import json, csv, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = '/media/kavinder/hdd3/RAM/compress_stage1/backward'
views, scenes = [], []
for s in ('bicycle', 'garden', 'room'):
    J = json.load(open(f'{D}/{s}/eval.json')); P = J['per_view']
    mean = {m: {k: float(np.mean([r[k] for r in v])) for k in v[0] if k not in ('scene', 'model', 'cam', 'count')} for m, v in P.items()}
    views += [r for v in P.values() for r in v]
    for m in P:
        row = dict(scene=s, model=m, count=J['counts'][m], **mean[m])
        if m in ('longest', 'cost', 'real'):
            d = json.load(open(f'{D}/{s}/{m}/decode.json')); gap = mean['direct25']['psnr'] - mean['input10']['psnr']
            row.update(psnr_minus_input10=mean[m]['psnr'] - mean['input10']['psnr'], psnr_minus_direct25=mean[m]['psnr'] - mean['direct25']['psnr'],
                       gap_recovered=(mean[m]['psnr'] - mean['input10']['psnr']) / gap if gap > 0 else '',
                       views_better_than_input10=sum(a['psnr'] > b['psnr'] for a, b in zip(P[m], P['input10'])), n_views=len(P[m]),
                       **{k: d[k] for k in ('K10', 'after_batch1', 'after_batch2', 'reload_count', 'decode_sec', 'peak_gpu_gb', 'peak_rss_gb', 'input_bytes', 'output_bytes')})
        else:
            row['ply_bytes'] = os.path.getsize(dict(input10=f'{D}/../runs/{s}/A_0.1', direct25=f'{D}/../runs/{s}/A_0.25', dense=f'{D}/../data/models/{s}/point_cloud/iteration_30000')[m] + '/point_cloud.ply')
        scenes.append(row)
for name, rows in (('per_view', views), ('per_scene', scenes)):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f'{H}/results/{name}.csv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
for r in scenes:
    print(r['scene'], r['model'], r['count'], 'P %.3f S %.4f L %.4f' % (r['psnr'], r['ssim'], r['lpips']),
          '| vs25 P %.2f S %.4f L %.4f' % (r['psnr_vs_direct25'], r['ssim_vs_direct25'], r['lpips_vs_direct25']) if 'psnr_vs_direct25' in r else '',
          '| dIn %.3f gap %.3f up %d/%d sec %.1f rss %.2f gpu %.2f' % (r['psnr_minus_input10'], r['gap_recovered'], r['views_better_than_input10'], r['n_views'], r['decode_sec'], r['peak_rss_gb'], r['peak_gpu_gb']) if 'gap_recovered' in r else '',
          r.get('ply_bytes', ''))
