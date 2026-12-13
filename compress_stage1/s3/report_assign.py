"""report_assign.py: summary table + gate for the assignment pilot -> assign/report/{summary.md, summary.json}."""
import json, os
S1 = '/media/kavinder/hdd3/RAM/compress_stage1'; A = f'{S1}/assign'; SC = ['bicycle', 'garden', 'room']
J = lambda p: json.load(open(p))
rows = {}
for s in SC:
    e0 = J(f'{S1}/runs/{s}/eval_0.1.json'); rp = J(f'{A}/{s}/replay.json'); r = J(f'{A}/{s}/search/result.json'); ev = J(f'{A}/{s}/search/eval.json')
    dg = J(f'{S1}/runs2/explore/diagnose_{s}.json')['render']['only']['only_pred_opacity']
    rows[s] = dict(
        nanogs=(e0['A']['psnr'], e0['A']['lpips']), replay=(rp['replay_psnr'], rp['replay_lpips']), opt=(ev['psnr'], ev['lpips']),
        opacity_only_dpsnr=dg, b500=(e0['B500']['psnr'], e0['B500']['lpips']),
        K=r['K'], K_reload_search=r['K_reload'], K_reload_eval=ev['K_reload'], kept=r['kept_splats'],
        frac_changed=r['frac_kept_changed_group'], groups_touched=r['groups_touched'], eligible_groups=r['eligible_groups_start'],
        measured_distinct=r['measured_distinct'], accepted=r['accepted_total'], sizes_fixed=r['group_sizes_unchanged'],
        obj0=r['obj_identity'], obj1=r['obj_final_loop'], fresh_minus_loop=r['obj_fresh_minus_loop'], replay_vs_loop=r['maxdiff_replay_vs_loop'],
        search_s=r['search_s_total'], peak_GB=r['peak_mem_GB'], zero_rounds=sum(x['accepted'] == 0 for x in r['round_log']),
        replay_pass=rp['pass'])
    rows[s]['d_psnr'] = rows[s]['opt'][0] - rows[s]['nanogs'][0]; rows[s]['d_lpips'] = rows[s]['opt'][1] - rows[s]['nanogs'][1]
mean = lambda f: sum(f(rows[s]) for s in SC) / 3
n_gain = sum(rows[s]['d_psnr'] >= 0.5 for s in SC); dl_mean = mean(lambda r: r['d_lpips'])
min_frac = min(rows[s]['frac_changed'] for s in SC); replay_ok = all(rows[s]['replay_pass'] for s in SC)
if not replay_ok or min_frac < 0.01: decision = 'INCONCLUSIVE'
elif n_gain >= 2 and dl_mean < 0: decision = 'ADVANCE'
else: decision = 'CLOSE (gate missed)'
f = lambda x: f'{x:.3f}'; g = lambda x: f'{x:.4f}'; sd = lambda x: f'{x:+.3f}'; sl = lambda x: f'{x:+.4f}'
L = ['# Assignment pilot: summary (development scenes bicycle, garden, room; 10% of original count)', '',
     'Held-out photos, LLFF hold, PSNR (dB) / LPIPS-VGG. Fixed endpoint R = 100 (amendment A1). GPU shared with other jobs: times are contended.', '',
     '| arm | ' + ' | '.join(f'{s} PSNR | {s} LPIPS' for s in SC) + ' | mean PSNR | mean LPIPS |', '|---' * 9 + '|']
def arm(name, key):
    v = [rows[s][key] for s in SC]
    return f'| {name} | ' + ' | '.join(f'{f(p)} | {g(l)}' for p, l in v) + f' | {f(sum(p for p, _ in v) / 3)} | {g(sum(l for _, l in v) / 3)} |'
L += [arm('official NanoGS (Stage 1 A)', 'nanogs'), arm('unchanged replay (instrumented tree)', 'replay'), arm('optimized assignments (R = 100)', 'opt')]
L += ['| *context:* predicted opacity only (Stage 2 diagnosis, ΔPSNR vs NanoGS) | ' + ' | '.join(f'{sd(rows[s]["opacity_only_dpsnr"])} | n/a' for s in SC)
      + f' | {sd(mean(lambda r: r["opacity_only_dpsnr"]))} | n/a |', arm('*context:* 500-step refinement (Stage 1 B500)', 'b500'), '',
      '## Optimized minus official NanoGS', '', '| scene | ΔPSNR | ΔLPIPS | ≥ +0.5 dB |', '|---|---|---|---|']
L += [f'| {s} | {sd(rows[s]["d_psnr"])} | {sl(rows[s]["d_lpips"])} | {"yes" if rows[s]["d_psnr"] >= 0.5 else "no"} |' for s in SC]
L += [f'| equal-scene mean | {sd(mean(lambda r: r["d_psnr"]))} | {sl(dl_mean)} | {n_gain}/3 |', '',
      '## Search and integrity', '', '| scene | K | K after reload | kept splats | changed group | groups touched / eligible | moves tested (distinct) | accepted | zero-accept rounds | train obj start → end | fresh − loop | replay vs loop | group sizes fixed | search time | peak mem |',
      '|---' * 15 + '|']
for s in SC:
    r = rows[s]
    L.append(f'| {s} | {r["K"]:,} | {r["K_reload_eval"]:,} | {r["kept"]:,} | {100*r["frac_changed"]:.2f}% | {r["groups_touched"]:,} / {r["eligible_groups"]:,} | {r["measured_distinct"]:,} | {r["accepted"]:,} | {r["zero_rounds"]}/100 | '
             f'{r["obj0"]:.5f} → {r["obj1"]:.5f} ({100*(r["obj1"]/r["obj0"]-1):+.2f}%) | {r["fresh_minus_loop"]:.1e} | {r["replay_vs_loop"]:.1e} | {r["sizes_fixed"]} | {r["search_s"]/3600:.2f} h | {r["peak_GB"]:.2f} GB |')
L += ['', f'Replay check (exact K, bitwise PLY, zero pixel difference, ΔPSNR = ΔLPIPS = 0): {"passed on all scenes" if replay_ok else "FAILED"}.', '',
      '## Decision', '', f'Gate: ≥ +0.5 dB over NanoGS on ≥ 2 of 3 scenes AND lower equal-scene mean LPIPS; inconclusive if replay fails or < 1% of kept splats change group.',
      f'Scenes with ≥ +0.5 dB: {n_gain}/3. Mean ΔLPIPS: {sl(dl_mean)}. Minimum reassignment: {100*min_frac:.2f}%.', '', f'**{decision}**']
os.makedirs(f'{A}/report', exist_ok=True)
open(f'{A}/report/summary.md', 'w').write('\n'.join(L) + '\n')
json.dump(dict(rows=rows, n_gain=n_gain, mean_d_lpips=dl_mean, mean_d_psnr=mean(lambda r: r['d_psnr']), min_frac_changed=min_frac, decision=decision),
          open(f'{A}/report/summary.json', 'w'), indent=1)
print('\n'.join(L))
