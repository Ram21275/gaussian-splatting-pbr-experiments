"""analyze.py : CSVs, grouped bootstrap, frozen decision rules and crop sheets from the full local diagnostic (protocol.md)."""
import sys, os, json, csv, numpy as np, torch
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.append(f'{H}/../s9')
from local import *
from evaluate import sheet

OUT = f'{H}/results'; SEL = ('random', 'longest', 'cost', 'real', 'rotated')

def per_parent(r):
    E, Eg = np.array(r['E_bank']), np.array(r['Eg_bank']); c = r['choice']
    out = dict(parent=r['E_parent'], oracle=E.min(), **{s: E[c[s]] for s in SEL[:4]}, rotated=np.mean([E[c[f'rot{k}']] for k in range(3)]))
    g = dict(parent=r['Eg_parent'], oracle=Eg[r['oracle']], **{s: Eg[c[s]] for s in SEL[:4]}, rotated=np.mean([Eg[c[f'rot{k}']] for k in range(3)]))
    return out, g

def boot(x, y, blocks, n=2000):
    """paired difference of sums x - y, resampling spatial blocks"""
    u, inv = np.unique(blocks, return_inverse=True); d = np.bincount(inv, x - y); rng = np.random.default_rng(SEED)
    s = d[rng.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), [float(np.quantile(s, .025)), float(np.quantile(s, .975))]

def analyse():
    os.makedirs(OUT, exist_ok=True); names = ('parent', 'oracle') + SEL; summ = {}; rows_csv = []
    for scene in SCENES:
        J = json.load(open(f'{D}/{scene}/full.json')); rows = J['rows']; V = {k: np.zeros(len(rows)) for k in names}; G = {k: np.zeros(len(rows)) for k in names}
        for i, r in enumerate(rows):
            e, g = per_parent(r)
            for k in names: V[k][i], G[k][i] = e[k], g[k]
            rows_csv.append(dict(scene=scene, splat=r['splat'], block=r['block'], size_quartile=r['size_quartile'], visible=r['visible'], n_cameras=len(r['cams']),
                                 **{f'E_{k}': e[k] for k in names}, **{f'Eg_{k}': g[k] for k in names}, E_true=r['E_true'], oracle_index=r['oracle'],
                                 **{f'choice_{k}': v for k, v in r['choice'].items()}, image_change_oracle=r['change_vs_parent'][r['oracle']],
                                 top_neighbour_share=r['top_neighbour_share']))
        blocks = np.array([r['block'] for r in rows]); S = {k: float(v.sum()) for k, v in V.items()}
        headroom = 1 - S['oracle'] / S['parent']; denom = S['longest'] - S['oracle']
        frac = (S['longest'] - S['real']) / denom if denom > 1e-12 * len(rows) else None
        beats = all(S['real'] < S[k] for k in ('longest', 'cost', 'rotated'))
        ties = {k: float(np.mean(np.abs(V[k] - V['parent']) <= 1e-15)) for k in ('oracle', 'real')}
        summ[scene] = dict(n=len(rows), blocks=int(len(np.unique(blocks))), invisible=int(sum(not r['visible'] for r in rows)), sum_E=S,
                           sum_Eg={k: float(v.sum()) for k, v in G.items()}, headroom=float(headroom), beats_controls=bool(beats), gap_fraction=None if frac is None else float(frac),
                           neighbour_pass=bool(beats and frac is not None and frac >= 0.2),
                           diff={f'{a}-{b}': boot(V[a], V[b], blocks) for a, b in (('oracle', 'parent'), ('real', 'longest'), ('real', 'cost'), ('real', 'rotated'), ('real', 'parent'))},
                           parents_better_than_unsplit={k: float(np.mean(V[k] < V['parent'] - 1e-15)) for k in ('oracle',) + SEL},
                           median_E={k: float(np.median(v)) for k, v in V.items()}, tie_with_parent=ties,
                           real_picks_oracle=float(np.mean([r['choice']['real'] == r['oracle'] for r in rows])),
                           one_neighbour_dominates=float(np.mean([r['top_neighbour_share'] > 0.5 for r in rows])), checks=J['checks'])
    hp = sum(summ[s]['headroom'] >= 0.10 for s in SCENES) >= 2; np_ = sum(summ[s]['neighbour_pass'] for s in SCENES) >= 2
    decision = dict(headroom_pass=bool(hp), neighbour_pass=bool(np_), run_decoder=bool(hp and np_))
    json.dump(dict(scenes=summ, decision=decision), open(f'{OUT}/local_summary.json', 'w'), indent=1)
    w = csv.DictWriter(open(f'{OUT}/per_parent.csv', 'w'), fieldnames=list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
    with open(f'{OUT}/per_scene.csv', 'w') as f:
        w = csv.writer(f); w.writerow(['scene', 'n', 'blocks', 'invisible'] + [f'sum_E_{k}' for k in names] + [f'sum_Eg_{k}' for k in names] + ['headroom', 'gap_fraction', 'neighbour_pass', 'seconds'])
        for s in SCENES:
            m = summ[s]; w.writerow([s, m['n'], m['blocks'], m['invisible']] + [m['sum_E'][k] for k in names] + [m['sum_Eg'][k] for k in names] + [m['headroom'], m['gap_fraction'], m['neighbour_pass'], m['checks']['sec']])
    for s in SCENES:
        m = summ[s]; print(s, 'headroom %.3f gap %s beats %s' % (m['headroom'], m['gap_fraction'], m['beats_controls']))
        print('  sum E/parent', {k: round(v / m['sum_E']['parent'], 3) for k, v in m['sum_E'].items()}, 'invisible', m['invisible'])
        print('  sum Eg/parent', {k: round(v / m['sum_Eg']['parent'], 3) for k, v in m['sum_Eg'].items()})
        print('  better than unsplit', {k: round(v, 2) for k, v in m['parents_better_than_unsplit'].items()}, 'real=oracle', round(m['real_picks_oracle'], 2), 'one-neighbour', round(m['one_neighbour_dominates'], 2))
        print('  diff/parent', {k: [round(v[0] / m['sum_E']['parent'], 3), [round(x / m['sum_E']['parent'], 3) for x in v[1]]] for k, v in m['diff'].items()})
        print('  checks', json.dumps(m['checks']))
    print(decision)

@torch.no_grad()
def crops(scene):
    """oracle gains most while the real choice is worst; largest real regressions; median parents"""
    rows = json.load(open(f'{D}/{scene}/full.json'))['rows']; V = [per_parent(r)[0] for r in rows]; vis = [i for i, r in enumerate(rows) if r['visible']]
    missed = sorted([i for i in vis if V[i]['oracle'] < V[i]['parent']], key=lambda i: -(V[i]['real'] - V[i]['oracle']))[:3]
    regress = sorted([i for i in vis if i not in missed], key=lambda i: -(V[i]['real'] - V[i]['parent']))[:2]
    mid = sorted(vis, key=lambda i: V[i]['parent'])[len(vis) // 2:][:2]
    hdr, mu, op, sc, q, sh, app = L.read_ply(L.official_ply(scene)); S = dict(mu=mu, sc=sc, q=q, op=op, sh=sh); tr = trace(scene)
    ids = np.array([r['splat'] for r in rows]); P = take(S, ids); nodes = tr.roots[ids] - tr.L; _, CA, CB, _ = candidates(hdr, app, P, bank(), f'{scene}/full_cand')
    R = Rend(scene); buf = Buf(R, S); out = []
    for cap, idx in (('oracle helps, neighbours miss', missed), ('largest regression vs unsplit', regress), ('median parent', mid)):
        for k in idx:
            r = rows[k]; i = r['splat']; one = lambda X, j: take(X, slice(j, j + 1))
            tc = buf.pack(cat(*[{x: tr.NP[x][tr.ch[nodes[k:k + 1], s]] for x in KEYS} for s in (0, 1)]))
            cand = lambda c: buf.pack(cat(one(CA, k * 16 + c), one(CB, k * 16 + c)))
            alts = [tc, None, cand(r['oracle']), cand(r['choice']['real']), cand(r['choice']['longest']), cand(r['choice']['cost']), cand(r['choice']['rot0'])]
            ci = r['cams'][0]; ims = []
            for a in alts:
                buf.put(i, a); ims.append(R.render(ci).cpu())
            buf.restore(); cam = R.cams[ci]
            v = torch.tensor([*mu[i], 1.0], device='cuda', dtype=torch.float32); x = v @ cam.full_proj_transform; z = float((v @ cam.world_view_transform)[2])
            W_, H_ = cam.image_width, cam.image_height; px = (float(x[0] / x[3]) + 1) * W_ / 2; py = (float(x[1] / x[3]) + 1) * H_ / 2
            side = int(np.clip(8 * float(sc[i].max()) * W_ / (2 * math.tan(cam.FoVx / 2)) / z, 48, 192))
            x0 = int(np.clip(px - side / 2, 0, W_ - side)); y0 = int(np.clip(py - side / 2, 0, H_ - side))
            cut = lambda t: t[:, y0:y0 + side, x0:x0 + side]
            tile = lambda t: Image.fromarray((t.permute(1, 2, 0).numpy() * 255 + .5).astype(np.uint8)).resize((192, 192), Image.NEAREST)
            photo = cut(cam.original_image[:3].clamp(0, 1).cpu()); tiles = [tile(t) for t in [photo] + [cut(x) for x in ims]]
            diff = [(cut(x) - cut(ims[0])).abs().mean(0, keepdim=True) for x in ims]; gain = 1.0 / max(float(max(d.max() for d in diff)), 1e-6)
            dtiles = [Image.new('RGB', (192, 192), 'white')] + [tile((d * gain).clamp(0, 1).expand(3, -1, -1)) for d in diff]
            e = V[k]; out.append((f'{cap}: splat {i} {cam.image_name} {side}px | E/unsplit oracle {e["oracle"] / max(e["parent"], 1e-30):.2f} real {e["real"] / max(e["parent"], 1e-30):.2f}', tiles))
            out.append((f'  |render - target| for the row above, x{gain:.0f} (black = equal)', dtiles))
    sheet(out, ['photo', 'true children (target)', 'unsplit parent', 'oracle', 'real neighbours', 'longest axis', 'official cost', 'rotated nbrs'], f'{OUT}/crops_{scene}.png', 192)

if __name__ == '__main__':
    analyse()
    for s in SCENES: crops(s)
