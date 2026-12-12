"""choose.py: development-only selection from the leave-one-scene-out grid -> runs2/selected.json (protocol 'Tuning').
Per method family (one1, iter2, iter4, flow): the configuration with the highest mean test PSNR over the 3 folds
(LPIPS breaks ties within 0.05 dB). For the flow, the step count is chosen the same way. The best simpler predictor is the
best of one1 / iter2 / iter4 by the same score. Refuses to run unless every grid cell has all 3 folds evaluated."""
import sys, os, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid import DEV, CONFIGS, FAMILIES, cfg_name, R2
from common import dump

def score(fam, cfg, tag):
    P, L = [], []
    for sc in DEV:
        e = f'{R2}/loso_pred/{cfg_name(fam, cfg)}/{sc}/{tag}/eval.json'
        if not os.path.exists(e): raise SystemExit(f'missing {e}: grid not finished')
        d = json.load(open(e)); P.append(d['psnr']); L.append(d['lpips'])
    return sum(P) / 3, sum(L) / 3

def best(cands):
    """cands: list of (key, psnr, lpips). Highest PSNR; within 0.05 dB of it, lowest LPIPS."""
    top = max(c[1] for c in cands); near = [c for c in cands if c[1] >= top - 0.05]
    return min(near, key=lambda c: c[2])

table, chosen = [], {}
for fam in FAMILIES:
    tags = ['flow1', 'flow2', 'flow4'] if fam == 'flow' else [fam]
    cands = []
    for cfg in CONFIGS:
        for tag in tags:
            p, l = score(fam, cfg, tag); cands.append(((cfg, tag), p, l)); table.append(dict(family=fam, config=cfg_name(fam, cfg), tag=tag, psnr=p, lpips=l))
    (cfg, tag), p, l = best(cands); chosen[fam] = dict(config=cfg, name=cfg_name(fam, cfg), tag=tag, psnr=p, lpips=l)
simple = best([(f, chosen[f]['psnr'], chosen[f]['lpips']) for f in ('one1', 'iter2', 'iter4')])[0]
out = dict(chosen=chosen, best_simple=simple, flow_steps=chosen['flow']['tag'], table=table)
dump(f'{R2}/selected.json', out); print(json.dumps({k: v for k, v in out.items() if k != 'table'}, indent=1))
