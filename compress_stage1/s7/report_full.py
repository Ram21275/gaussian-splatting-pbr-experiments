"""report_full.py: tables and the frozen full-scene decision rule (protocol.md section 9) -> results/full_report.{json,md}"""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L
from scipy.stats import binomtest
SC = ('bicycle', 'garden', 'room'); ARMS = ('official', 'B', 'C', 'Calpha'); NAME = dict(official='A (official)', B='B (sharpness)', C='C (damage)', Calpha='Calpha (opacity-only)')

def main():
    E = {s: json.load(open(f'{L.AMP}/{s}/full/eval.json')) for s in SC}
    ENC = {s: {a: json.load(open(f'{L.AMP}/{s}/full/{a}/encode.json')) for a in ARMS} for s in SC}
    m = lambda s, a, k: E[s]['arms'][a][k]
    d = {(x, y): {s: dict(dL=m(s, x, 'lpips') - m(s, y, 'lpips'), dP=m(s, x, 'psnr') - m(s, y, 'psnr'),
                         dEdge=m(s, x, 'mae_edge') - m(s, y, 'mae_edge'), dOff=m(s, x, 'mae_off') - m(s, y, 'mae_off')) for s in SC}
         for x, y in (('C', 'official'), ('C', 'B'), ('Calpha', 'official'), ('B', 'official'))}
    mean = lambda pair, k: float(np.mean([d[pair][s][k] for s in SC]))
    pv = [a['lpips'] - b['lpips'] for s in ('garden', 'room') for a, b in zip(E[s]['arms']['C']['per_view'], E[s]['arms']['official']['per_view'])]
    neg, pos = sum(x < 0 for x in pv), sum(x > 0 for x in pv); p = binomtest(neg, neg + pos, 0.5).pvalue if neg + pos else 1.0
    CA = d[('C', 'official')]; mL = mean(('C', 'official'), 'dL')
    conds = dict(mean_dL_lt0=mL < 0, garden_dL_lt0=CA['garden']['dL'] < 0, room_dL_lt0=CA['room']['dL'] < 0,
                 mean_dL_CB_lt0=mean(('C', 'B'), 'dL') < 0, mean_dPSNR_ge_m005=mean(('C', 'official'), 'dP') >= -0.05,
                 sign_test=bool(p < 0.05 and neg > pos))
    if all(conds.values()): dec = 'PASS'
    elif mL >= 0 or (CA['garden']['dL'] >= 0 and CA['room']['dL'] >= 0): dec = 'FAIL'
    else: dec = 'INCONCLUSIVE'
    checks = {s: {a: E[s]['arms'][a]['check'] for a in ARMS} for s in SC}
    ok = all(c['count_ok'] and c['layout_identical'] and c['all_float32'] and c['bytes_equal_official'] and c['finite'] for s in SC for c in checks[s].values())
    off_ident = {s: ENC[s]['official'].get('identical_to_stage1') for s in SC}
    rep = dict(decision=dec, conditions=conds, sign_test=dict(n_views=len(pv), C_better=neg, C_worse=pos, p=p),
               mean_dL=mL, deltas={f'{x}-{y}': v for (x, y), v in d.items()}, means={f'{x}-{y}': {k: mean((x, y), k) for k in ('dL', 'dP', 'dEdge', 'dOff')} for (x, y) in d},
               file_checks_all_ok=ok, official_identical_to_stage1=off_ident, mask_sha={s: E[s]['mask_sha'] for s in SC})
    enc = {}
    for s in SC:
        for a in ARMS:
            r = ENC[s][a]; bk = sum(x['official_greedy_sec'] for x in r['rounds']) if a != 'official' else 0.0
            enc[f'{s}/{a}'] = dict(sec=r['sec'], sec_excl_bookkeeping=r['sec'] - bk, score_sec=sum(x.get('score_sec', 0) for x in r['rounds']),
                                   peak_rss_gb=r['peak_rss_gb'], peak_gpu_gb=r['peak_gpu_gb'], load=r['host']['loadavg_end'], K=r['K'], bytes=r['bytes'],
                                   changed_frac=[x.get('changed_frac') for x in r['rounds']], contested=[x.get('contested') for x in r['rounds']],
                                   accepted_merges=[x['pairs'] for x in r['rounds']])
    rep['encoder'] = enc; rep['host'] = ENC['bicycle']['official']['host']
    R = f'{H}/results'; json.dump(rep, open(f'{R}/full_report.json', 'w'), indent=1, default=float)
    L_ = ['# Adaptive-merge pilot: full-scene results (protocol section 9, commit 92e3042)', '', f'**Decision under the frozen rule: {dec}**', '',
          '| condition | met |', '|---|---|'] + [f'| {k} | {v} |' for k, v in conds.items()] + ['',
          f'Sign test (per-view ΔLPIPS C − A, garden + room, {len(pv)} views): C better {neg}, worse {pos}, p = {p:.3g}', '',
          '## Held-out scores per scene (bicycle supplied the diagnostic; garden and room are new)', '',
          '| scene | arm | PSNR | LPIPS | MAE edge | MAE off-edge |', '|---|---|---|---|---|---|']
    for s in SC:
        for a in ARMS: L_.append(f'| {s} | {NAME[a]} | {m(s, a, "psnr"):.4f} | {m(s, a, "lpips"):.5f} | {m(s, a, "mae_edge"):.5f} | {m(s, a, "mae_off"):.5f} |')
    L_ += ['', '## Paired differences (ΔLPIPS: negative favours the first arm; ΔPSNR: POSITIVE favours the first arm; ΔMAE: negative favours the first arm)', '',
           '| comparison | scene | ΔLPIPS | ΔPSNR (dB) | ΔMAE edge | ΔMAE off-edge |', '|---|---|---|---|---|---|']
    for (x, y), v in d.items():
        for s in SC + ('mean',):
            r = v[s] if s != 'mean' else {k: mean((x, y), k) for k in ('dL', 'dP', 'dEdge', 'dOff')}
            L_.append(f'| {x} − {y} | {s} | {r["dL"]:+.5f} | {r["dP"]:+.4f} | {r["dEdge"]:+.5f} | {r["dOff"]:+.5f} |')
    L_ += ['', '## Encoder (CPU NanoGS + GPU scoring; arms run one after another)', '',
           '| scene/arm | wall s | wall s excl. bookkeeping | scoring s | peak RSS GB | peak GPU GB | load avg (1/5/15 min) | changed merges by round |',
           '|---|---|---|---|---|---|---|---|']
    for k, v in enc.items():
        cf = ', '.join('—' if c is None else f'{100 * c:.1f}%' for c in v['changed_frac'])
        L_.append(f'| {k} | {v["sec"]:.0f} | {v["sec_excl_bookkeeping"]:.0f} | {v["score_sec"]:.0f} | {v["peak_rss_gb"]:.1f} | {v["peak_gpu_gb"]:.1f} | '
                  f'{", ".join(f"{x:.1f}" for x in v["load"])} | {cf} |')
    L_ += ['', f'Host: {rep["host"]}', '', f'File checks (count = K, identical layout, float32, bytes equal official, finite) all pass: {ok}. '
           f'Official arm byte-identical to Stage 1: {off_ident}.']
    open(f'{R}/full_report.md', 'w').write('\n'.join(L_) + '\n'); print('\n'.join(L_))

if __name__ == '__main__': main()
