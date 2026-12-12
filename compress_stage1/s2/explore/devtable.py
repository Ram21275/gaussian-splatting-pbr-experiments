"""devtable.py: development table (bicycle, garden, room, equal-scene mean) from the leave-one-scene-out predictions, using
the configuration selected by choose.py (same configuration on all three folds). Rows: merge-only, 500/5,000-step refinement,
direct (one1), iterative (iter2, iter4), flow (selected steps, plus 1/2/4 steps with the same configuration).
Writes runs2/dev_report/devtable.md and devtable.json. Exits non-zero if any expected evaluation is missing."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grid import DEV, R2
from common import S1, dump
sel = json.load(open(f'{R2}/selected.json')); ch = sel['chosen']
rows = []   # (label, nfe, {scene: dict(psnr, lpips, time)})
def stage1(key):
    out = {}
    for s in DEV:
        e = json.load(open(f'{S1}/runs/{s}/eval_0.1.json'))[key]; out[s] = dict(psnr=e['psnr'], lpips=e['lpips'])
        if key.startswith('B') and key != 'B0':
            n = key[1:]; rf = json.load(open(f'{S1}/runs/{s}/B_0.1/refine.json')); tj = f'{R2}/dev_timing/{s}.json'
            if os.path.exists(tj):
                t = json.load(open(tj)); out[s]['time'] = t['dense_load_s'] + t['A_load_s'] + t['dense_render_s'] + rf['ckpt'][n]['sec'] + t['export_s']
            out[s]['upd'] = rf['ckpt'][n]['sec']
    return out
def learned(name, tag):
    out = {}
    for s in DEV:
        d = f'{R2}/loso_pred/{name}/{s}/{tag}'
        if not os.path.exists(f'{d}/eval.json'): sys.exit(f'missing {d}/eval.json')
        e = json.load(open(f'{d}/eval.json')); p = json.load(open(f'{d}/predict.json')); pt = p['prep_times']
        out[s] = dict(psnr=e['psnr'], lpips=e['lpips'], K=e['n'], inf=p['t_inference'],
                      time=pt['load_dense'] + pt['load_A'] + pt['knn'] + p['t_model_load'] + p['t_inference'] + p['t_write'])
    return out
rows.append(('merge-only A', 0, stage1('A'))); rows.append(('refine 500', '-', stage1('B500'))); rows.append(('refine 5,000', '-', stage1('B5000')))
for fam, lab in (('one1', 'direct (one-step)'), ('iter2', 'iterative T=2'), ('iter4', 'iterative T=4')):
    rows.append((f"{lab} [{ch[fam]['config']}]", int(fam[-1]), learned(ch[fam]['name'], fam)))
fs = ch['flow']
for st in ('flow1', 'flow2', 'flow4'):
    rows.append((f"flow {st[4:]} step{'s' if st != 'flow1' else ''} [{fs['config']}]{' (selected)' if st == fs['tag'] else ''}", int(st[4:]), learned(fs['name'], st)))
merge_s = {s: json.load(open(f'{S1}/runs/{s}/A_0.1/merge.json'))['sec'] for s in DEV}
A = rows[0][2]
L = ['| method | NFE | ' + ' | '.join(f'{s} PSNR (Δ) / LPIPS (Δ)' for s in DEV) + ' | mean PSNR (Δ) / LPIPS (Δ) | after-merge time (s), mean |', '|' + '---|' * (len(DEV) + 4)]
J = []
for lab, nfe, r in rows:
    cells = [f"{r[s]['psnr']:.3f} ({r[s]['psnr']-A[s]['psnr']:+.3f}) / {r[s]['lpips']:.4f} ({r[s]['lpips']-A[s]['lpips']:+.4f})" for s in DEV]
    mp = np.mean([r[s]['psnr'] for s in DEV]); ml = np.mean([r[s]['lpips'] for s in DEV])
    ap = np.mean([A[s]['psnr'] for s in DEV]); al = np.mean([A[s]['lpips'] for s in DEV])
    ts = [r[s].get('time') for s in DEV]; tm = f"{np.mean(ts):.1f}" if all(t is not None for t in ts) else (f"updates only {np.mean([r[s]['upd'] for s in DEV]):.1f}" if 'upd' in r[DEV[0]] else '-')
    L.append(f'| {lab} | {nfe} | ' + ' | '.join(cells) + f' | {mp:.3f} ({mp-ap:+.3f}) / {ml:.4f} ({ml-al:+.4f}) | {tm} |')
    J.append(dict(method=lab, nfe=nfe, per_scene=r, mean_psnr=mp, mean_lpips=ml, d_psnr=mp - ap, d_lpips=ml - al))
L.append(f"\nShared NanoGS merge (CPU), before either path: " + ', '.join(f'{s} {merge_s[s]:.0f} s' for s in DEV) + '.')
L.append('Times were measured on a GPU shared with other users\' jobs (contended); learned-path time = dense+merged load, kNN, model load, inference, export; refinement time = dense+merged load, target rendering, updates, export.')
os.makedirs(f'{R2}/dev_report', exist_ok=True); open(f'{R2}/dev_report/devtable.md', 'w').write('\n'.join(L) + '\n')
dump(f'{R2}/dev_report/devtable.json', dict(rows=J, merge_s=merge_s, selected=ch)); print('\n'.join(L))
