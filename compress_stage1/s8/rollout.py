"""rollout.py enc <scene> <arm> <frac> | eval <scene> <frac> : complete NanoGS rollouts with the replaced ranking (protocol.md).
Encode time is end to end: PLY read, pruning, every round, PLY write."""
import sys, os, json, time, resource, numpy as np, torch
from common import *
ARMS = ('official', 'analytic', 'ridge', 'mlp', 'ridge_eps', 'mlp_eps')

def enc(scene, arm, frac):
    torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    hdr, app, N0, raw = read_dense(scene); K = target_of(N0, frac)
    spent = [0.0]; sc = None if arm == 'official' else scorer(arm, scene)
    def timed(S, E, w):
        t = time.time(); k = sc(S, E, w); spent[0] += time.time() - t; return k
    S = loop(prune(raw), N0, K, None if sc is None else timed)
    d = f'{D}/{scene}/roll_{frac}/{arm}'; os.makedirs(d, exist_ok=True); p = f'{d}/point_cloud.ply'
    L.store_ply(p, hdr, S['mu'], np.clip(S['op'], 0, 1).astype(np.float32), S['sc'], S['q'], S['sh'], app); sec = time.time() - t0
    assert len(S['mu']) == K and all(np.isfinite(S[k]).all() for k in KEYS)
    r = dict(scene=scene, arm=arm, frac=frac, K=K, sec=sec, score_sec=spent[0], peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
             peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, load=os.getloadavg(), sha=L.sha(p))
    if arm == 'official' and frac == 0.1: r['identical_to_stage1'] = r['sha'] == L.sha(L.official_ply(scene))
    json.dump(r, open(f'{d}/encode.json', 'w'), indent=1); print('RESULT', json.dumps(r))

@torch.no_grad()
def evaluate(scene, frac):
    sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te = sc.getTestCameras(); del g0; torch.cuda.empty_cache()
    from lpipsPyTorch.modules.lpips import LPIPS
    lp = LPIPS('vgg', '0.1').cuda().eval(); R = torch.load(f'{L.S1}/runs/{scene}/dense_test_renders.pt', weights_only=True); out = {}
    for arm in ARMS:
        p = f'{D}/{scene}/roll_{frac}/{arm}/point_cloud.ply'
        if not os.path.exists(p): continue
        g = s1.GaussianModel(a.sh_degree); g.load_ply(p); assert g.get_xyz.shape[0] == s1.count_ply(p); per = []
        for c, ref in zip(te, R):
            im = s1.rend(g, c); gt = c.original_image[:3].cuda().clamp(0, 1)
            per.append(dict(cam=c.image_name, psnr=float(s1.psnr(im[None], gt[None]).item()), lpips=float(lp(im[None], gt[None]).item()),
                            psnr_dense=float(s1.psnr(im[None], ref.cuda().float()[None]).item())))
        out[arm] = dict(per_view=per, **{k: float(np.mean([x[k] for x in per])) for k in ('psnr', 'lpips', 'psnr_dense')})
        print(scene, frac, arm, {k: round(out[arm][k], 4) for k in ('psnr', 'lpips', 'psnr_dense')}, flush=True); del g; torch.cuda.empty_cache()
    json.dump(out, open(f'{D}/{scene}/eval_{frac}.json', 'w'), indent=1)

if __name__ == '__main__':
    if sys.argv[1] == 'enc': enc(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    else: evaluate(sys.argv[2], float(sys.argv[3]))
