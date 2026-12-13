"""report_q4.py -> q4/report/{summary.md, summary.json}"""
import json, os
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'; Q = f'{S1}/q4'; SC = ['bicycle', 'garden', 'room']
B = {s: json.load(open(f'{Q}/{s}/eval_B.json')) for s in SC}; C = {s: json.load(open(f'{Q}/{s}/eval_C.json')) for s in SC if os.path.exists(f'{Q}/{s}/eval_C.json')}
CJ = {s: json.load(open(f'{Q}/{s}/clip.json')) for s in SC}; trig = json.load(open(f'{Q}/trigger.json'))
V = {s: dict(B[s]['variants'], **(C[s]['variants'] if s in C else {})) for s in SC}
for s in SC:
    V[s]['A* fp32 (context)'] = B[s]['fp32']; r6 = V[s]['A*6 reference']; r6['geometry_bytes'] = V[s]['A*4 min/max nearest']['geometry_bytes']
    r6.setdefault('encoder_s', V[s]['A*4 min/max nearest']['encoder_s'])   # same quantize+pack path (pilot stream, re-decoded here)
ORDER = ['A* fp32 (context)', 'A*6 reference', 'A*4 min/max nearest', 'A*4 clipped nearest', 'A*4 clipped + single rounding', 'A*4 clipped + pair rounding']
ORDER = [o for o in ORDER if all(o in V[s] for s in SC)]
mean = lambda f: sum(f(s) for s in SC) / 3
L = ['# 4-bit appearance follow-up: summary (bicycle, garden, room; fitted A*, frozen 10% NanoGS geometry)', '',
     'Held-out photos (LLFF hold), official PSNR (dB) / LPIPS-VGG. All 4-bit variants use the same container, header size, bit packing and decoder;',
     'only the stored per-channel ranges (clipping) or the chosen codes (rounding) differ. GPU shared with other jobs (times contended).', '',
     '## Held-out quality', '', '| variant | ' + ' | '.join(f'{s} PSNR | {s} LPIPS' for s in SC) + ' | mean PSNR | mean LPIPS |', '|---' * 9 + '|']
for o in ORDER:
    L.append(f'| {o} | ' + ' | '.join(f'{V[s][o]["psnr"]:.3f} | {V[s][o]["lpips"]:.4f}' for s in SC) + f' | {mean(lambda s: V[s][o]["psnr"]):.3f} | {mean(lambda s: V[s][o]["lpips"]):.4f} |')
base, ref = 'A*4 min/max nearest', 'A*6 reference'
L += ['', '## Recovery of the 4→6-bit gap (0% = min/max 4-bit, 100% = fitted 6-bit)', '', '| method | ' + ' | '.join(f'{s} PSNR | {s} LPIPS' for s in SC) + ' | mean-gap PSNR | mean-gap LPIPS |', '|---' * 9 + '|']
rec = {}
for o in [x for x in ORDER if x.startswith('A*4') and x != base]:
    rp = {s: (V[s][o]['psnr'] - V[s][base]['psnr']) / (V[s][ref]['psnr'] - V[s][base]['psnr']) for s in SC}
    rl = {s: (V[s][base]['lpips'] - V[s][o]['lpips']) / (V[s][base]['lpips'] - V[s][ref]['lpips']) for s in SC}
    mp = mean(lambda s: V[s][o]['psnr'] - V[s][base]['psnr']) / mean(lambda s: V[s][ref]['psnr'] - V[s][base]['psnr'])
    ml = mean(lambda s: V[s][base]['lpips'] - V[s][o]['lpips']) / mean(lambda s: V[s][base]['lpips'] - V[s][ref]['lpips'])
    rec[o] = dict(psnr=rp, lpips=rl, mean_psnr=mp, mean_lpips=ml)
    L.append(f'| {o} | ' + ' | '.join(f'{100*rp[s]:.0f}% | {100*rl[s]:.0f}%' for s in SC) + f' | {100*mp:.0f}% | {100*ml:.0f}% |')
L += ['', f'4→6-bit gap being recovered (6-bit − min/max 4-bit): ' + ', '.join(f'{s} {V[s][ref]["psnr"] - V[s][base]["psnr"]:+.3f} dB / {V[s][ref]["lpips"] - V[s][base]["lpips"]:+.4f}' for s in SC)]
if 'A*4 clipped + pair rounding' in ORDER:
    d = {s: (V[s]['A*4 clipped + pair rounding']['psnr'] - V[s]['A*4 clipped + single rounding']['psnr'], V[s]['A*4 clipped + pair rounding']['lpips'] - V[s]['A*4 clipped + single rounding']['lpips']) for s in SC}
    L += ['', '## Value of pairing at equal compute (pair − single; identical probes and coordinate updates)', '', '| scene | ΔPSNR | ΔLPIPS |', '|---|---|---|']
    L += [f'| {s} | {d[s][0]:+.3f} | {d[s][1]:+.4f} |' for s in SC] + [f'| mean | {mean(lambda s: d[s][0]):+.3f} | {mean(lambda s: d[s][1]):+.4f} |']
L += ['', '## Bytes, time, training loss', '', '| scene | variant | header B | geometry MB | appearance MB | total B | encoder s | decode s | train MSE |', '|---' * 9 + '|']
for s in SC:
    for o in [x for x in ORDER if x != 'A* fp32 (context)']:
        v = V[s][o]; L.append(f'| {s} | {o} | {v.get("header_bytes", "")} | {v.get("geometry_bytes", 0)/1e6:.2f} | {v.get("appearance_bytes", 0)/1e6:.3f} | {v["total_bytes"]:,} | '
                              f'{v.get("encoder_s", float("nan")):.1f} | {v["decode_s"]:.3f} | {v["train_data_term"]:.6f} |')
    L.append(f'| {s} | A* fp32 | | | | | | | {V[s]["A* fp32 (context)"]["train_data_term"]:.6f} |')
L += ['', 'Encoder time: min/max = quantize + pack; clipped = range selection (training renders) + quantize + pack; rounding = clipped selection + gradient + probes + solve.',
      '', '## Error attribution: constant-colour (DC) vs view-dependent coefficients (nearest rounding; relative to A* fp32)', '',
      '| grid | quantized part | ' + ' | '.join(f'{s} ΔPSNR | {s} ΔLPIPS' for s in SC) + ' | mean ΔPSNR | mean ΔLPIPS | mean Δtrain MSE |', '|---' * 10 + '|']
for k in B['bicycle']['attribution']:
    f = lambda s, x: B[s]['attribution'][k][x] - B[s]['fp32'][x]
    g, part = k.split(' | ')
    L.append(f'| {g} | {part} | ' + ' | '.join(f'{f(s, "psnr"):+.3f} | {f(s, "lpips"):+.4f}' for s in SC) + f' | {mean(lambda s: f(s, "psnr")):+.3f} | {mean(lambda s: f(s, "lpips")):+.4f} | {mean(lambda s: f(s, "train_data_term")):+.6f} |')
L += ['', '## Selected clip fractions (training views only)', '', '| scene | p DC | p band 1 | p band 2 | p band 3 | values clipped | range / min-max range (DC, b1, b2, b3) | train MSE min/max → clipped |', '|---' * 8 + '|']
for s in SC:
    c = CJ[s]; L.append(f'| {s} | ' + ' | '.join(f'{x:g}' for x in c['p_band']) + f' | {100*c["frac_clipped_values"]:.2f}% | ' + ', '.join(f'{x:.2f}' for x in c['range_ratio_band']) + f' | {c["data_minmax"]:.6f} → {c["data_clipped"]:.6f} |')
R = {s: {m: json.load(open(f'{Q}/{s}/round_{m}/round.json')) for m in ('single', 'pair')} for s in SC}
L += ['', '## Stage C computed on training views only (not scored on held-out photos: trigger not met)', '',
      '| scene | train MSE: fp32 / clipped nearest / single / pair | pairs (frac splats paired) | coord updates (each) | codes changed vs nearest: single / pair | rounding time single / pair |', '|---' * 6 + '|']
for s in SC:
    a, b = R[s]['single'], R[s]['pair']
    L.append(f'| {s} | {B[s]["fp32"]["train_data_term"]:.6f} / {a["data_nearest"]:.6f} / {a["data_method"]:.6f} / {b["data_method"]:.6f} | {b["n_pairs"]:,} ({100*b["frac_paired"]:.0f}%) | {a["coord_updates"]:,} | '
             f'{100*a["frac_codes_changed_vs_nearest"]:.1f}% / {100*b["frac_codes_changed_vs_nearest"]:.1f}% | {a["encoder_s"]:.0f} s / {b["encoder_s"]:.0f} s |')
chk = dict(baseline_byte_identical=all(B[s]['baseline_byte_identical'] for s in SC), baseline_reproduced=all(B[s]['baseline_reproduced'] for s in SC), ref6_reproduced=all(B[s]['ref6_reproduced'] for s in SC))
L += ['', f'Checks: {chk}; every stream decoded independently with exact K, bit-identical geometry/opacity, equal header and total bytes (asserted).',
      f'Stage-C trigger (clipped nearest trails 6-bit by ≥ 0.2 dB mean): gap {trig["mean_gap_clipped_to_6bit_dB"]:+.3f} dB → stage C {"run" if trig["stageC"] else "not run"}.']
os.makedirs(f'{Q}/report', exist_ok=True); open(f'{Q}/report/summary.md', 'w').write('\n'.join(L) + '\n')
json.dump(dict(recovery=rec, checks=chk, trigger=trig), open(f'{Q}/report/summary.json', 'w'), indent=1); print('\n'.join(L))
