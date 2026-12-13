"""eval_appear.py <scene>: encode the 8 variants (A0, A* x {fp32, 4, 6, 8 bits}), decode each file independently, verify K and
bit-identical geometry/opacity, score on held-out photos (s1.metrics) and the training data term. -> appear/<scene>/eval.json"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 's3'))
from alib import S1, read_raw, set_model, s1_cpu_images
from codec import encode, timed_decode
import torch
scene = sys.argv[1]; D = f'{S1}/appear/{scene}'; os.makedirs(f'{D}/streams', exist_ok=True)
s1 = s1_cpu_images(); from gaussian_renderer import render
Aply = f'{S1}/runs/{scene}/A_0.1/point_cloud.ply'; raw0 = read_raw(Aply); K = raw0.shape[0]
fit = json.load(open(f'{D}/fit/fit.json')); assert fit['config']['epochs'] == 30 and fit['config']['lam'] == 0.1
Astar = np.load(f'{D}/fit/A_star.npy'); assert Astar.shape == (K, 48)
rawS = raw0.copy(); rawS[:, 11:] = Astar
args, _, sc = s1.load_scene(scene, ply=Aply); tr, te = sc.getTrainCameras(), sc.getTestCameras(); BG = s1.BG
T = torch.load(f'{S1}/runs/{scene}/dense_train_renders.pt').cuda()
@torch.no_grad()
def data_term(g): return float(np.mean([((render(c, g, s1.PIPE, BG)['render'] - t.float()) ** 2).mean().item() for c, t in zip(tr, T)]))
out = dict(scene=scene, K=K, variants={}); A = json.load(open(f'{S1}/runs/{scene}/eval_0.1.json'))
for name, raw in (('A0', raw0), ('Astar', rawS)):
    for b in (32, 4, 6, 8):
        p = f'{D}/streams/{name}_b{b}.gsap'; info = encode(p, raw, b); assert os.path.getsize(p) == info['total_bytes']
        dec, h, dt = timed_decode(p)
        assert dec.shape[0] == K and h['K'] == K and np.array_equal(dec[:, :11], raw0[:, :11])
        if b == 32: assert np.array_equal(dec, raw)
        g = set_model(s1.GaussianModel(args.sh_degree), torch.tensor(dec, device='cuda')); assert g.get_xyz.shape[0] == K
        m, per = s1.metrics(g, te); v = dict(bits=b, **info, decode_s=dt, K_decoded=int(g.get_xyz.shape[0]), geometry_identical=True,
                                             psnr=m['psnr'], lpips=m['lpips'], train_data_term=data_term(g),
                                             coef_rmse_vs_source=float(np.sqrt(((dec[:, 11:] - raw[:, 11:]) ** 2).mean())), per_cam=per)
        out['variants'][f'{name}_b{b}'] = v; print(scene, name, b, {k: v[k] for k in ('total_bytes', 'appearance_bytes', 'decode_s', 'psnr', 'lpips', 'train_data_term')}, flush=True)
        del g; torch.cuda.empty_cache()
v0 = out['variants']['A0_b32']
out['baseline_reproduced'] = bool(abs(v0['psnr'] - A['A']['psnr']) <= 1e-6 and abs(v0['lpips'] - A['A']['lpips']) <= 1e-6)
out['stage1_A'] = dict(psnr=A['A']['psnr'], lpips=A['A']['lpips']); out['stage1_B500'] = dict(psnr=A['B500']['psnr'], lpips=A['B500']['lpips'])
out['fit_data_end_vs_eval'] = out['variants']['Astar_b32']['train_data_term'] - fit['data_end']
json.dump(out, open(f'{D}/eval.json', 'w'), indent=1); print('baseline_reproduced', out['baseline_reproduced'], 'fit_check', out['fit_data_end_vs_eval'])
