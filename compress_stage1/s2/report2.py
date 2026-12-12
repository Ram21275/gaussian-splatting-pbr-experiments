"""report2.py: Stage 2 held-out tables (exits non-zero unless all 10 held-out scenes are complete for every method) and the frozen decision check -> report2/heldout.csv, report2/dev_loso.csv, report2/tables.md.
Selections (flow step count, best simpler predictor, best learned overall) come from runs2/selected.json (development only)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid import R2, HELDOUT, FAMILIES
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'; os.makedirs(f'{S1}/report2', exist_ok=True)
# 3DGS paper, Ours-30K (arXiv 2308.04079 Tables 5, 6, 8, 9)
PAPER = dict(bicycle=(25.246, .205), flowers=(21.520, .336), garden=(27.410, .103), stump=(26.550, .210), treehill=(22.490, .317),
             room=(30.632, .220), counter=(28.700, .204), kitchen=(30.317, .129), bonsai=(31.980, .205),
             truck=(25.187, .148), train=(21.097, .218), drjohnson=(28.766, .244), playroom=(30.044, .241))
sel = json.load(open(f'{R2}/selected.json')); ch = sel['chosen']
FLOW_TAG, SIMPLE = sel['flow_steps'], sel['best_simple']
SIMPLE_TAG = ch[SIMPLE]['tag']
BEST_LEARNED = 'flow' if ch['flow']['psnr'] > ch[SIMPLE]['psnr'] else SIMPLE           # chosen on development folds
tags = {'one1': 'one1', 'iter2': 'iter2', 'iter4': 'iter4', 'flow1': 'flow', 'flow2': 'flow', 'flow4': 'flow'}

missing = []
for s in HELDOUT:
    need = [f'{S1}/runs/{s}/G.json', f'{S1}/runs/{s}/eval_0.1.json', f'{S1}/runs/{s}/A_0.1/merge.json', f'{S1}/runs/{s}/B_0.1/refine.json', f'{R2}/cache/{s}.pt']
    need += [f"{R2}/final_pred/{ch[fam]['name']}/{s}/{tag}/{f}" for tag, fam in tags.items() for f in ('eval.json', 'predict.json', 'point_cloud.ply')]
    missing += [p for p in need if not os.path.exists(p)]
if missing: sys.exit('held-out results incomplete (all 10 scenes x all methods are required):\n  ' + '\n  '.join(missing))
rows = []
for s in HELDOUT:
    G = json.load(open(f'{S1}/runs/{s}/G.json')); E = json.load(open(f'{S1}/runs/{s}/eval_0.1.json'))
    M = json.load(open(f'{S1}/runs/{s}/A_0.1/merge.json')); Rf = json.load(open(f'{S1}/runs/{s}/B_0.1/refine.json'))
    for k in ('dense_load_s', 'dense_render_s'): assert k in G, f'{s}: G.json lacks {k} (made by the pre-timing s1.py)'
    assert 'A_load_s' in Rf and 'export_s' in Rf, f'{s}: refine.json lacks timing fields'
    pp, pl = PAPER[s]; dense_ok = (G['psnr'] >= pp - 0.5) and (G['lpips'] <= pl + 0.02)
    pre = None
    base = dict(scene=s, N=G['N'], K_target=M['K_target'], dense_psnr=G['psnr'], dense_lpips=G['lpips'], paper_psnr=pp, paper_lpips=pl, dense_ok=dense_ok)
    merge_s = M['sec']
    def add(method, ev, k, t_post):
        rows.append(dict(base, method=method, K=k, psnr=ev['psnr'], lpips=ev['lpips'], psnr_vs_dense=ev.get('psnr_vs_dense'),
                         time_after_merge_s=t_post, time_end_to_end_s=None if t_post is None else merge_s + t_post, merge_s=merge_s))
    add('merge_only', E['A'], E['A']['n'], 0.0)
    for n in (500, 5000):
        t = G['dense_load_s'] + Rf['A_load_s'] + G['dense_render_s'] + Rf['ckpt'][str(n)]['sec'] + Rf['export_s'][str(n)]   # load dense+merged, render targets, n updates, export
        add(f'refine{n}', E[f'B{n}'], E[f'B{n}']['n'], t)
    for tag, fam in tags.items():
        d = f"{R2}/final_pred/{ch[fam]['name']}/{s}/{tag}"
        ev = json.load(open(f'{d}/eval.json')); pj = json.load(open(f'{d}/predict.json')); pt = pj['prep_times']
        t = pt['load_dense'] + pt['load_A'] + pt['knn'] + pj['t_model_load'] + pj['t_inference'] + pj['t_write']   # load dense+merged, neighbours, model, inference, export
        add(tag, ev, ev['n'], t)
H = pd.DataFrame(rows); H.to_csv(f'{S1}/report2/heldout.csv', index=False)
pd.DataFrame(sel['table']).to_csv(f'{S1}/report2/dev_loso.csv', index=False)

o = ['## Development selections (leave-one-scene-out, dev scenes only)\n', pd.DataFrame(sel['table']).round(4).to_markdown(index=False),
     f"\nChosen: {json.dumps({k: (v['name'], v['tag']) for k, v in ch.items()})}; flow steps {FLOW_TAG}; best simpler {SIMPLE} ({SIMPLE_TAG}); best learned on dev {BEST_LEARNED}\n"]
o.append('## Held-out scenes (real photos)\n')
o.append(H.pivot_table(index='scene', columns='method', values='psnr').round(2).to_markdown())
o.append('\nLPIPS\n'); o.append(H.pivot_table(index='scene', columns='method', values='lpips').round(4).to_markdown())
o.append('\nSplat count K (read back)\n'); o.append(H.pivot_table(index='scene', columns='method', values='K').to_markdown())
o.append('\nEnd-to-end time (s), dense PLY on disk -> K-splat PLY\n'); o.append(H.pivot_table(index='scene', columns='method', values='time_end_to_end_s').round(1).to_markdown())
o.append('\nTime after the shared NanoGS merge (s)\n'); o.append(H.pivot_table(index='scene', columns='method', values='time_after_merge_s').round(2).to_markdown())
o.append('\nDense check (one-sided, Stage 1 rule)\n'); o.append(H.drop_duplicates('scene')[['scene', 'dense_psnr', 'paper_psnr', 'dense_lpips', 'paper_lpips', 'dense_ok']].round(3).to_markdown(index=False))

inc = H[H.dense_ok]; sc = sorted(inc.scene.unique()); n = len(sc)
def col(m, v): return inc[inc.method == m].set_index('scene').loc[sc, v]
o.append(f'\n## Decision check ({n} held-out scenes pass the dense check)\n')
if n:
    o.append('Means over included scenes:\n'); o.append(inc.groupby('method')[['psnr', 'lpips', 'time_end_to_end_s', 'time_after_merge_s']].mean().round(4).to_markdown())
    f, s_ = col(FLOW_TAG, 'psnr'), col(SIMPLE_TAG, 'psnr'); fl, sl = col(FLOW_TAG, 'lpips'), col(SIMPLE_TAG, 'lpips')
    dp, wins, dl = (f - s_).mean(), int((f > s_).sum()), (fl - sl).mean(); need = 7   # fixed by protocol: >= 7 wins; excluded scenes cannot count as wins
    adv = dp >= 0.2 and wins >= need and dl <= 0.002
    o.append(f"\n- Flow ({FLOW_TAG}) vs best simpler ({SIMPLE_TAG}): mean dPSNR {dp:+.3f} dB (need >= +0.2), PSNR wins {wins} of {n} included / 10 held-out (need >= {need}), "
             f"mean dLPIPS {dl:+.4f} (need <= +0.002) -> **flow {'ADVANCES' if adv else 'does NOT advance'}**")
    bl = FLOW_TAG if BEST_LEARNED == 'flow' else SIMPLE_TAG
    lp, rp = col(bl, 'psnr'), col('refine500', 'psnr'); ll, rl = col(bl, 'lpips'), col('refine500', 'lpips')
    lt, rt = col(bl, 'time_end_to_end_s'), col('refine500', 'time_end_to_end_s')
    o.append(f"- Best learned on dev ({bl}) vs refinement 500: mean dPSNR {(lp - rp).mean():+.3f} dB, wins {int((lp > rp).sum())}/{n}, mean dLPIPS {(ll - rl).mean():+.4f}, "
             f"end-to-end {lt.mean():.1f} s vs {rt.mean():.1f} s, after merge {col(bl, 'time_after_merge_s').mean():.2f} s vs {col('refine500', 'time_after_merge_s').mean():.2f} s")
    o.append(f"- Share of the refine-5000 gain recovered (mean over scenes): {bl} {((lp - col('merge_only', 'psnr')) / (col('refine5000', 'psnr') - col('merge_only', 'psnr'))).mean():.2f}, "
             f"refine500 {((rp - col('merge_only', 'psnr')) / (col('refine5000', 'psnr') - col('merge_only', 'psnr'))).mean():.2f}")
open(f'{S1}/report2/tables.md', 'w').write('\n'.join(o) + '\n'); print('\n'.join(o))
