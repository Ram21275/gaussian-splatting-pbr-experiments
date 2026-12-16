"""report.py <scene>: frozen analysis of diag.json (protocol.md, 'Analysis and decision rule')."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L, probe as PB
BOOT, BOOT_SEED, MIN_N, CLOSE_MARGIN = 2000, 99, 150, 0.05

def credit(Se, Sf, De, Df):
    Se, Sf = np.asarray(Se, float), np.asarray(Sf, float); p = (Se - Sf) * (De - Df); return np.where(Se == Sf, 0.5, (p > 0).astype(float))

def table(rows, norm_of, target='D'):
    """per comparison: round, cell, |dD| and the A/B/C (and C-component) credits"""
    out = []
    for rn, r in rows:
        n = np.array(norm_of[rn]); e, f = r['e'], r['f']; te, tf = np.array(e['terms']), np.array(f['terms'])
        S = dict(A=(e['cost'], f['cost']), B=(PB.B_score(te, n), PB.B_score(tf, n)), C=(PB.C_score(te, n), PB.C_score(tf, n)),
                 C_alpha=(te[0], tf[0]), C_colour=(te[1], tf[1]))
        out.append(dict(round=rn, cell=r['cell'], dD=abs(e[target] - f[target]), **{k: float(credit(a, b, e[target], f[target])) for k, (a, b) in S.items()}))
    return out

def boot(T, keys, rng):
    """cluster bootstrap over spatial cells (all rounds of a cell form one cluster): 95% percentile CIs of mean credits / differences"""
    cells = np.array([t['cell'] for t in T]); uc = np.unique(cells); idx = {c: np.nonzero(cells == c)[0] for c in uc}
    V = {k: np.array([t[k] for t in T]) for k in ('A', 'B', 'C')}
    stat = lambda ii: dict(A=V['A'][ii].mean(), B=V['B'][ii].mean(), C=V['C'][ii].mean(), CA=(V['C'] - V['A'])[ii].mean(), CB=(V['C'] - V['B'])[ii].mean())
    bs = [stat(np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])) for _ in range(BOOT)]
    return {k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in keys}, len(uc)

def main(scene):
    D = f'{L.AMP}/{scene}'; res = json.load(open(f'{D}/diag.json')); rng = np.random.default_rng(BOOT_SEED)
    norm_of = {rn: R['norm'] for rn, R in res['rounds'].items()}; floor = {rn: R['floor'] for rn, R in res['rounds'].items()}
    allrows = [(rn, r) for rn, R in res['rounds'].items() for r in R['rows']]
    nocam = sum(1 for _, r in allrows if not r['cams']); rows = [(rn, r) for rn, r in allrows if r['cams']]
    rep = dict(scene=scene, comparisons=len(allrows), no_visible_camera=nocam)
    for target in ('D', 'Dg'):
        T = table(rows, norm_of, target); below = [t for t in T if t['dD'] < floor[t['round']]]; Tk = [t for t in T if t['dD'] >= floor[t['round']]]
        m = lambda X, k: float(np.mean([t[k] for t in X])) if X else float('nan')
        out = dict(n_scored=len(T), n_below_floor=len(below), n_above_floor=len(Tk),
                   pooled={k: m(Tk, k) for k in ('A', 'B', 'C', 'C_alpha', 'C_colour')},
                   pooled_including_ties_as_half={k: float(np.mean([0.5 if t['dD'] < floor[t['round']] else t[k] for t in T])) for k in ('A', 'B', 'C')},
                   by_round={rn: dict(n=len([t for t in Tk if t['round'] == rn]), **{k: m([t for t in Tk if t['round'] == rn], k) for k in ('A', 'B', 'C')})
                             for rn in res['rounds']})
        out['pooled']['C_minus_A'] = out['pooled']['C'] - out['pooled']['A']; out['pooled']['C_minus_B'] = out['pooled']['C'] - out['pooled']['B']
        for rn, b in out['by_round'].items(): b['C_minus_A'] = b['C'] - b['A']; b['C_minus_B'] = b['C'] - b['B']
        out['ci95'], out['n_clusters'] = boot(Tk, ('A', 'B', 'C', 'CA', 'CB'), rng) if Tk else ({}, 0)
        for rn, b in out['by_round'].items():                        # reporting only (amendment A1): per-round cluster-bootstrap CIs
            Tr = [t for t in Tk if t['round'] == rn]; b['ci95'], b['n_clusters'] = boot(Tr, ('A', 'B', 'C', 'CA', 'CB'), rng) if Tr else ({}, 0)
        rep[target] = out
    # camera sharing: diag.py draws one camera list per comparison (from the shared splat) and renders both members with it
    rep['cameras'] = dict(one_camera_list_per_comparison=all('cams' in r and 'cams' not in r['e'] and 'cams' not in r['f'] for _, r in rows),
                          cams_per_comparison={str(k): sum(1 for _, r in rows if len(r['cams']) == k) for k in range(1, 5)},
                          distinct_cameras=len({c for _, r in rows for c in r['cams']}))
    P = rep['D']; ci = P['ci95']
    rounds_both = sum(1 for b in P['by_round'].values() if b['n'] and b['C_minus_A'] > 0 and b['C_minus_B'] > 0)
    if P['n_above_floor'] < MIN_N: dec = 'INCONCLUSIVE'
    elif ci['CA'][0] > 0 and ci['CB'][0] > 0 and rounds_both >= 2: dec = 'ADVANCE'
    elif ci['CA'][1] < CLOSE_MARGIN or ci['CB'][1] < CLOSE_MARGIN: dec = 'CLOSE'
    else: dec = 'INCONCLUSIVE'
    rep['decision'] = dict(outcome=dec, rounds_with_C_above_both=rounds_both, rule='protocol.md: ADVANCE if CI95(C-A) and CI95(C-B) lower > 0 and C beats '
                           'both in >= 2 rounds; else CLOSE if either CI95 upper < 0.05; else INCONCLUSIVE; INCONCLUSIVE if < 150 above-floor comparisons')
    # runtime
    sec = [x[4] for R in res['rounds'].values() for x in R['ref_terms']][5:]
    rep['runtime'] = dict(probe_sec_per_pair_median=float(np.median(sec)), probe_sec_per_pair_p90=float(np.percentile(sec, 90)),
                          note='B and C share one probe call (before image reused); A is the official edge cost, computed for every edge by NanoGS anyway')
    rep['runtime'].update(json.load(open(f'{D}/cost_timing.json')) if os.path.exists(f'{D}/cost_timing.json') else {})
    # 32 x 32 stability (fixed sample: first 40 scored early-round comparisons)
    st = [r for r in res['rounds']['early']['rows'] if r['cams'] and 'terms32' in r.get('e', {})]
    if st:
        t16 = np.array([r[k]['terms'] for r in st for k in 'ef']); t32 = np.array([r[k]['terms32'] for r in st for k in 'ef'])
        c16 = PB.C_score(t16, np.median(t16, 0)); c32 = PB.C_score(t32, np.median(t32, 0))
        from scipy.stats import spearmanr
        sg = np.mean(np.sign(c16[0::2] - c16[1::2]) == np.sign(c32[0::2] - c32[1::2]))
        rho = float(spearmanr(c16, c32).correlation)
        rep['stability_32'] = dict(n_comparisons=len(st), spearman_C=rho, pair_order_agreement=float(sg), stable=bool(rho >= 0.9 and sg >= 0.9))
    json.dump(rep, open(f'{D}/report.json', 'w'), indent=1); print(json.dumps(rep, indent=1))

if __name__ == '__main__': main(sys.argv[1])
