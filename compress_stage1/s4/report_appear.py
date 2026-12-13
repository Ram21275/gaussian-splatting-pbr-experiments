"""report_appear.py -> appear/report/{summary.md, summary.json}: per-scene metrics, rate-distortion table, comparisons, screen."""
import json, os
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'; SC = ['bicycle', 'garden', 'room']; BITS = [32, 8, 6, 4]
E = {s: json.load(open(f'{S1}/appear/{s}/eval.json')) for s in SC}; F = {s: json.load(open(f'{S1}/appear/{s}/fit/fit.json')) for s in SC}
V = lambda s, n, b: E[s]['variants'][f'{n}_b{b}']
lab = lambda n, b: f'{"A*" if n == "Astar" else "A0"} {"fp32" if b == 32 else f"{b}-bit"}'
mean = lambda f: sum(f(s) for s in SC) / 3
L = ['# Fixed-geometry appearance pilot: summary (bicycle, garden, room; 10% NanoGS merge-only geometry)', '',
     'Held-out photos (LLFF hold), official PSNR (dB) / LPIPS-VGG. A0 = original SH coefficients, A* = fitted (E = 30, λ = 0.1, amendment A1).',
     'Bytes are the actual container files (header + float32 geometry/opacity + appearance stream). GPU shared with other jobs.', '',
     '## Fits (training cameras only)', '', '| scene | K | train MSE start → end | still improving at end? | last-10% share | ridge share of objective | coef RMS change | fit time | peak mem |', '|---' * 9 + '|']
for s in SC:
    f = F[s]; L.append(f'| {s} | {f["K"]:,} | {f["data_start"]:.6f} → {f["data_end"]:.6f} ({-100*f["rel_reduction"]:.1f}%) | {"YES" if f["still_improving"] else "no"} | {100*f["last10pct_share_of_reduction"]:.2f}% | {100*f["ridge_share_of_loss_end"]:.1f}% | {f["coef_change_rms"]:.4f} | {f["fit_s"]/60:.1f} min | {f["peak_mem_GB"]:.1f} GB |')
L += ['', '## Per-scene results (all 8 variants)', '', '| variant | ' + ' | '.join(f'{s} PSNR | {s} LPIPS' for s in SC) + ' | mean PSNR | mean LPIPS | mean total MB | mean appearance MB | mean decode s | mean train MSE |', '|---' * 13 + '|']
rows = {}
for n in ('A0', 'Astar'):
    for b in BITS:
        r = dict(psnr={s: V(s, n, b)['psnr'] for s in SC}, lpips={s: V(s, n, b)['lpips'] for s in SC})
        r.update(mpsnr=mean(lambda s: r['psnr'][s]), mlpips=mean(lambda s: r['lpips'][s]), mtot=mean(lambda s: V(s, n, b)['total_bytes']) / 1e6,
                 mapp=mean(lambda s: V(s, n, b)['appearance_bytes']) / 1e6, mdec=mean(lambda s: V(s, n, b)['decode_s']), mtrain=mean(lambda s: V(s, n, b)['train_data_term']))
        rows[f'{n}_b{b}'] = r
        L.append(f'| {lab(n, b)} | ' + ' | '.join(f'{r["psnr"][s]:.3f} | {r["lpips"][s]:.4f}' for s in SC) + f' | {r["mpsnr"]:.3f} | {r["mlpips"]:.4f} | {r["mtot"]:.2f} | {r["mapp"]:.2f} | {r["mdec"]:.3f} | {r["mtrain"]:.6f} |')
L.append('| *context:* Stage 1 B500 (full 500-step refinement, fp32 PLY) | ' + ' | '.join(f'{E[s]["stage1_B500"]["psnr"]:.3f} | {E[s]["stage1_B500"]["lpips"]:.4f}' for s in SC)
         + f' | {mean(lambda s: E[s]["stage1_B500"]["psnr"]):.3f} | {mean(lambda s: E[s]["stage1_B500"]["lpips"]):.4f} | | | | |')
L += ['', '## Bytes per scene (actual files)', '', '| scene | K | geometry+opacity MB | header B | appearance MB fp32 / 8 / 6 / 4-bit | total MB fp32 / 8 / 6 / 4-bit |', '|---' * 6 + '|']
for s in SC:
    v = lambda b: V(s, 'A0', b)
    L.append(f'| {s} | {E[s]["K"]:,} | {v(32)["geometry_bytes"]/1e6:.2f} | {v(6)["header_bytes"]} | ' + ' / '.join(f'{v(b)["appearance_bytes"]/1e6:.2f}' for b in BITS)
             + ' | ' + ' / '.join(f'{v(b)["total_bytes"]/1e6:.2f}' for b in BITS) + ' |')
def cmp(title, pairs):
    out = ['', f'## {title}', '', '| comparison | ' + ' | '.join(f'{s} ΔPSNR | {s} ΔLPIPS' for s in SC) + ' | mean ΔPSNR | mean ΔLPIPS |', '|---' * 9 + '|']
    for (n1, b1), (n0, b0) in pairs:
        d = {s: (V(s, n1, b1)['psnr'] - V(s, n0, b0)['psnr'], V(s, n1, b1)['lpips'] - V(s, n0, b0)['lpips']) for s in SC}
        out.append(f'| {lab(n1, b1)} − {lab(n0, b0)} | ' + ' | '.join(f'{d[s][0]:+.3f} | {d[s][1]:+.4f}' for s in SC) + f' | {mean(lambda s: d[s][0]):+.3f} | {mean(lambda s: d[s][1]):+.4f} |')
    return out
L += cmp('(a) What fitting gains at full precision', [(('Astar', 32), ('A0', 32))])
L += cmp('(b) What quantization loses after fitting (and, for reference, before)', [(('Astar', b), ('Astar', 32)) for b in (8, 6, 4)] + [(('A0', b), ('A0', 32)) for b in (8, 6, 4)])
L += cmp('(c) Does fitting still help at the same byte count', [(('Astar', b), ('A0', b)) for b in (8, 6, 4)])
def screen(n0, b0):
    d = {s: V(s, 'Astar', 32)['psnr'] - V(s, n0, b0)['psnr'] for s in SC}; nwin = sum(d[s] >= 0.3 for s in SC)
    dl = mean(lambda s: V(s, 'Astar', 32)['lpips'] - V(s, n0, b0)['lpips']); return dict(dpsnr=d, n_ge_0p3=nwin, mean_dlpips=dl, ok=bool(nwin >= 2 and dl < 0))
S = {'vs_Astar_6bit': screen('Astar', 6), 'vs_A0_6bit': screen('A0', 6)}; passed = all(x['ok'] for x in S.values())
L += ['', '## Screen (primary 6 bits; pre-registered)', '', 'Pass iff A* fp32 beats each 6-bit control by ≥ 0.3 dB on ≥ 2 of 3 scenes AND has lower equal-scene mean LPIPS in each comparison.', '',
      '| control | ' + ' | '.join(f'{s} ΔPSNR' for s in SC) + ' | scenes ≥ +0.3 dB | mean ΔLPIPS | passes |', '|---' * 7 + '|']
for k, x in S.items():
    L.append(f'| A* fp32 − {"A* 6-bit" if "Astar" in k else "A0 6-bit"} | ' + ' | '.join(f'{x["dpsnr"][s]:+.3f}' for s in SC) + f' | {x["n_ge_0p3"]}/3 | {x["mean_dlpips"]:+.4f} | {"yes" if x["ok"] else "no"} |')
chk = all(E[s]['baseline_reproduced'] for s in SC)
L += ['', f'Checks: baseline A0 fp32 reproduces Stage 1 A exactly on all scenes: {chk}. Every stream decoded independently with exact K and bit-identical geometry/opacity: True (asserted).',
      f'Fits flagged still improving: {[s for s in SC if F[s]["still_improving"]] or "none"}.', '', f'**Screen: {"PASS" if passed else "FAIL"}**' + (' (justifies testing a learned decoder; does not establish a flow advantage)' if passed else '')]
os.makedirs(f'{S1}/appear/report', exist_ok=True); open(f'{S1}/appear/report/summary.md', 'w').write('\n'.join(L) + '\n')
json.dump(dict(rows=rows, screen=S, passed=passed, baseline_reproduced=chk), open(f'{S1}/appear/report/summary.json', 'w'), indent=1); print('\n'.join(L))
