"""fit.py: leave-one-scene-out ridge / MLP fits and the edge-ranking report (protocol.md)."""
import json, os, numpy as np, torch
from scipy.stats import spearmanr
from common import *

LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ARMS = ('ridge', 'mlp', 'ridge_eps', 'mlp_eps')
data = {s: json.load(open(f'{D}/{s}/labels.json'))['rows'] for s in SCENES}
col = lambda rows, k: np.array([r[k] for r in rows], np.float64)

def fit(arm, rows, lam, eps, seed=0):
    torch.manual_seed(seed); kind = arm.split('_')[0]
    F = torch.tensor(col(rows, 'feat'), dtype=torch.float32); med = F.median(0).values
    iqr = (torch.quantile(F, 0.75, 0) - torch.quantile(F, 0.25, 0)).clamp_min(1e-6)
    X = scale(F, med, iqr); y = torch.log(torch.tensor(col(rows, 't')) + eps).float()
    m = build(kind)
    with torch.no_grad(): (m if kind == 'ridge' else m[-1]).bias.fill_(float(y.median()))
    opt = torch.optim.Adam(m.parameters(), lr=0.01 if kind == 'ridge' else 0.003)
    for _ in range(3000):
        loss = torch.nn.functional.huber_loss(m(X)[:, 0], y, delta=1.0) + lam * sum((p ** 2).sum() for n, p in m.named_parameters() if n.endswith('weight'))
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(state=m.state_dict(), med=med, iqr=iqr, model=m)

def predict(f, rows):
    with torch.no_grad(): return f['model'](scale(torch.tensor(col(rows, 'feat'), dtype=torch.float32), f['med'], f['iqr']))[:, 0].numpy()

def top20(score, t, ids):
    n = max(1, int(round(0.2 * len(t)))); a = np.lexsort((ids, score))[:n]; b = np.lexsort((ids, t))[:n]; return len(set(a) & set(b)) / n

def metrics(rows, score, sub=None):
    """mean over snapshots of (Spearman, top-20% overlap); sub = row filter"""
    sp, ov = [], []
    for st in STAGES:
        ix = [k for k, r in enumerate(rows) if r['stage'] == st and (sub is None or sub(r))]
        if len(ix) < 5: continue
        t = col([rows[k] for k in ix], 't'); s = np.asarray(score)[ix]
        sp.append(spearmanr(s, t).statistic); ov.append(top20(s, t, col([rows[k] for k in ix], 'edge_id')))
    return float(np.mean(sp)), float(np.mean(ov))

def select_lambda(arm, src, eps):
    res = {}
    for lam in LAMS:
        v = [metrics(data[b], predict(fit(arm, data[a], lam, eps), data[b]))[0] for a, b in (src, src[::-1])]
        res[lam] = float(np.mean(v))
    return max(res, key=res.get), res

def main():
    os.makedirs(f'{D}/models', exist_ok=True); torch.set_num_threads(4); out = {}
    for scene in SCENES:
        src = [s for s in SCENES if s != scene]; rows = data[scene]; train = data[src[0]] + data[src[1]]
        nz = col(train, 't'); eps_alt = 1e-3 * float(np.median(nz[nz > 0]))
        scores = dict(official=col(rows, 'official'), analytic=col(rows, 'analytic'), kl256=col(rows, 'kl256'))
        o = dict(eps_alt=eps_alt, lam={}, lam_cv={}, seeds={})
        for arm in ARMS:
            eps = eps_alt if arm.endswith('_eps') else 1e-8
            lam, cv = select_lambda(arm, src, eps); f = fit(arm, train, lam, eps); o['lam'][arm] = lam; o['lam_cv'][arm] = cv
            torch.save(dict(state=f['state'], med=f['med'], iqr=f['iqr']), f'{D}/models/{arm}_{scene}.pt')
            scores[arm] = predict(f, rows)
            o['seeds'][arm] = [metrics(rows, predict(fit(arm, train, lam, eps, s), rows))[0] for s in range(1, 5)]
        subs = dict(all=None, frontier=lambda r: r['frontier'], visible=lambda r: r['n_cam'] > 0)
        o['metrics'] = {a: {k: metrics(rows, s, f) for k, f in subs.items()} for a, s in scores.items()}
        o['per_stage'] = {a: {st: float(spearmanr(s[[r['stage'] == st for r in rows]], col(rows, 't')[[r['stage'] == st for r in rows]]).statistic)
                              for st in STAGES} for a, s in scores.items()}
        t4, t8, ta = col(rows, 't'), col(rows, 't8'), col(rows, 't_alt'); both = np.array([r['n_cam'] >= 8 for r in rows])
        o['labels'] = dict(n=len(rows), zero=int((t4 == 0).sum()), no_camera=sum(r['n_cam'] == 0 for r in rows), quantiles=np.quantile(t4, [0, .1, .5, .9, 1]).tolist(),
                           spearman_4_vs_8={st: float(spearmanr(t4[m], t8[m]).statistic) for st in STAGES for m in [np.array([r['stage'] == st for r in rows])]},
                           spearman_4_vs_other4={st: float(spearmanr(t4[m], ta[m]).statistic) for st in STAGES for m in [np.array([r['stage'] == st for r in rows]) & both]},
                           frac_dense_error_down=float(np.mean([np.mean([v['d_dense'] for v in r['views']]) < 0 for r in rows if r['views']])),
                           frac_photo_error_down=float(np.mean([np.mean([v['d_photo'] for v in r['views']]) < 0 for r in rows if r['views']])),
                           spearman_t_vs_d_photo=float(spearmanr(t4, [np.mean([v['d_photo'] for v in r['views']]) if r['views'] else 0 for r in rows]).statistic))
        out[scene] = o
    json.dump(out, open(f'{D}/ranking.json', 'w'), indent=1)
    print('per scene: Spearman / top-20% overlap (all edges | frontier)')
    for s in SCENES:
        print(s, 'labels', out[s]['labels'])
        for a, m in out[s]['metrics'].items():
            print(f"  {a:10s} {m['all'][0]:+.3f} {m['all'][1]:.2f} | {m['frontier'][0]:+.3f} {m['frontier'][1]:.2f} | visible {m['visible'][0]:+.3f}",
                  ' seeds ' + ' '.join(f'{v:+.3f}' for v in out[s]['seeds'][a]) if a in ARMS else '')
    for mlp, ridge in (('mlp', 'ridge'), ('mlp_eps', 'ridge_eps')):
        gain = [out[s]['metrics'][mlp]['all'][0] - max(out[s]['metrics'][c]['all'][0] for c in ('official', 'analytic', ridge)) for s in SCENES]
        print(mlp, 'gain over best control per scene', [round(g, 3) for g in gain], 'median', round(float(np.median(gain)), 3))

if __name__ == '__main__': main()
