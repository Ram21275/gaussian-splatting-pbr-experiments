"""eval4.py <scene> --stage B|C: write each 4-bit variant with the unchanged container, decode it independently with
s4/codec.decode, verify K / geometry / header size, score on held-out photos. Stage B: baseline reproduction (byte-identical to
the pilot's Astar_b4 stream), 6-bit reference, clipped nearest, DC-vs-view-dependent attribution. Stage C: single / pair rounding.
-> q4/<scene>/eval_<stage>.json"""
import sys, os, json, time, filecmp, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from q4lib import *
import torch
scene, stage = sys.argv[1], sys.argv[sys.argv.index('--stage') + 1]
D = f'{Q4}/{scene}'; os.makedirs(f'{D}/streams', exist_ok=True); P = f'{S1}/appear/{scene}'
raw0, rawS = load(scene); A = rawS[:, 11:]; K = A.shape[0]; tr = Trainer(scene, raw0); s1 = tr.s1
pe = json.load(open(f'{P}/eval.json'))['variants']; cj = json.load(open(f'{D}/clip.json'))
lo_c, hi_c = np.array(cj['lo'], np.float32), np.array(cj['hi'], np.float32); lo_m, hi_m = minmax_grid(A)
def score_A(Ad):
    g = tr.model(Ad); m, per = s1.metrics(g, tr.te); del g; torch.cuda.empty_cache(); return m['psnr'], m['lpips'], per
def score_file(path, extra):
    raw, h, dt = codec.timed_decode(path)
    assert h['K'] == K and raw.shape == (K, 59) and np.array_equal(raw[:, :11], raw0[:, :11])
    p, l, per = score_A(raw[:, 11:])
    assert extra.get('total_bytes', os.path.getsize(path)) == os.path.getsize(path)
    return dict(extra, total_bytes=os.path.getsize(path), decode_s=dt, K_decoded=int(raw.shape[0]), geometry_identical=True,
                psnr=p, lpips=l, train_data_term=tr.data_term(raw[:, 11:]), per_cam=per)
out = dict(scene=scene, stage=stage, K=K, variants={})
if stage == 'B':
    t = time.time(); q = nearest(A, lo_m, hi_m); info = write(f'{D}/streams/minmax_nearest.gsap', raw0, q, lo_m, hi_m); enc = time.time() - t
    out['baseline_byte_identical'] = filecmp.cmp(f'{D}/streams/minmax_nearest.gsap', f'{P}/streams/Astar_b4.gsap', shallow=False)
    v = score_file(f'{D}/streams/minmax_nearest.gsap', dict(info, encoder_s=enc)); out['variants']['A*4 min/max nearest'] = v
    out['baseline_reproduced'] = bool(abs(v['psnr'] - pe['Astar_b4']['psnr']) <= 1e-6 and abs(v['lpips'] - pe['Astar_b4']['lpips']) <= 1e-6)
    v6 = score_file(f'{P}/streams/Astar_b6.gsap', dict(bits=6, appearance_bytes=pe['Astar_b6']['appearance_bytes'], header_bytes=pe['Astar_b6']['header_bytes']))
    out['variants']['A*6 reference'] = v6; out['ref6_reproduced'] = bool(abs(v6['psnr'] - pe['Astar_b6']['psnr']) <= 1e-6)
    t = time.time(); q = nearest(A, lo_c, hi_c); info = write(f'{D}/streams/clip_nearest.gsap', raw0, q, lo_c, hi_c); enc = time.time() - t
    assert info['header_bytes'] == out['variants']['A*4 min/max nearest']['header_bytes'] and info['total_bytes'] == out['variants']['A*4 min/max nearest']['total_bytes']
    out['variants']['A*4 clipped nearest'] = score_file(f'{D}/streams/clip_nearest.gsap', dict(info, encoder_s=enc + cj['select_s'], range_select_s=cj['select_s']))
    p, l, _ = score_A(A); out['fp32'] = dict(psnr=p, lpips=l, train_data_term=tr.data_term(A))
    att = {}
    for gname, (lo, hi) in (('min/max', (lo_m, hi_m)), ('clipped', (lo_c, hi_c))):
        Aq = deq(nearest(A, lo, hi), lo, hi)
        for part, cols in (('DC only quantized', slice(0, 3)), ('view-dependent only quantized', slice(3, 48)), ('all quantized', slice(0, 48))):
            Ad = A.copy(); Ad[:, cols] = Aq[:, cols]; p, l, _ = score_A(Ad)
            att[f'{gname} | {part}'] = dict(psnr=p, lpips=l, train_data_term=tr.data_term(Ad))
    out['attribution'] = att
else:
    base = json.load(open(f'{D}/eval_B.json'))['variants']['A*4 min/max nearest']
    for m in ('single', 'pair'):
        r = json.load(open(f'{D}/round_{m}/round.json')); codes = np.load(f'{D}/round_{m}/codes.npy'); assert codes.shape == (K, 48) and codes.max() <= L
        info = write(f'{D}/streams/clip_{m}.gsap', raw0, codes, lo_c, hi_c); assert info['total_bytes'] == base['total_bytes'] and info['header_bytes'] == base['header_bytes']
        out['variants'][f'A*4 clipped + {m} rounding'] = score_file(f'{D}/streams/clip_{m}.gsap', dict(info, encoder_s=cj['select_s'] + r['encoder_s'], range_select_s=cj['select_s'],
                                                                     rounding_s=r['encoder_s'], n_pairs=r['n_pairs'], coord_updates=r['coord_updates'], frac_codes_changed=r['frac_codes_changed_vs_nearest']))
json.dump(out, open(f'{D}/eval_{stage}.json', 'w'), indent=1)
print(json.dumps({k: ({kk: {x: vv[x] for x in ('psnr', 'lpips', 'total_bytes', 'train_data_term') if x in vv} for kk, vv in v.items()} if k == 'variants' else v)
                  for k, v in out.items() if k != 'attribution'}, indent=1))
