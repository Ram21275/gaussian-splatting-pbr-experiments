"""predict.py <model_dir> <scene> <out_root> [--steps n ...]: apply a trained predictor to a scene's merged model A_K.
Writes <out_root>/<scene>/<tag>/point_cloud.ply and predict.json (count read back, timings); skips variants already written.
one: 1 NFE. iter: the T it was trained with. flow: one output per --steps value (default 1 2 4), noise seed 0.
Timing covers: model load, building features/tokens, network inference, decoding, PLY export (CUDA-synchronised).
Neighbour search and PLY loading are timed in prep.py and added in the report."""
import sys, os, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from plyfile import PlyData

ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('scene'); ap.add_argument('out_root')
ap.add_argument('--steps', type=int, nargs='*', default=[1, 2, 4]); ap.add_argument('--chunk', type=int, default=65536)
a = ap.parse_args(); dev = 'cuda'
torch.cuda.synchronize(); t0 = time.time()
m = torch.load(f'{a.model}/final.pt', map_location='cpu', weights_only=False); st = m['stats']
net = Net().to(dev); net.load_state_dict(m['net']); net.eval(); mu, sd = st['mu'].to(dev), st['sd'].to(dev)
t_model = time.time() - t0
c = load_cache(a.scene); A = c['A'].to(dev); G = c['G'].to(dev); idd = c['idx_dense'].to(dev); ida = c['idx_merged'].to(dev)
variants = [(f"flow{n}", n) for n in a.steps] if st['method'] == 'flow' else [(f"{st['method']}{st['T']}", st['T'])]
gen = torch.Generator(device=dev); gen.manual_seed(0)
Z = torch.randn(A.shape, device=dev, generator=gen) if st['method'] == 'flow' else None    # one fixed draw, shared by all step counts
for tag, T in variants:
    out = f'{a.out_root}/{a.scene}/{tag}/point_cloud.ply'
    if os.path.exists(out.replace('point_cloud.ply', 'predict.json')): print('exists', out); continue
    torch.cuda.synchronize(); t0 = time.time(); P = torch.empty_like(A)
    with torch.no_grad():
        for i in range(0, len(A), a.chunk):
            j = slice(i, i + a.chunk); PA = A[j]
            own = own_feats(PA, c['med_logscale'])
            tok = torch.cat([tokens(PA, idd[j], G, True), tokens(PA, ida[j], A, False)], 1)
            ctx = net.encode(own, tok)
            zr = run_method(net, st['method'], T, own, ctx, z=Z[j] if Z is not None else None)
            P[j] = decode_residual(PA, zr * sd + mu)
    torch.cuda.synchronize(); t_inf = time.time() - t0
    Pn = P.cpu().numpy(); assert np.isfinite(Pn).all(), 'non-finite prediction'
    t0 = time.time(); write_like(c['A_ply'], out, Pn); t_write = time.time() - t0
    n = PlyData.read(out)['vertex'].count; assert n == len(A), (n, len(A))
    dump(out.replace('point_cloud.ply', 'predict.json'), dict(model=a.model, scene=a.scene, tag=tag, nfe=T, K=n, t_model_load=t_model,
         t_inference=t_inf, t_write=t_write, prep_times=c['times'], train_scenes=st['train']))
    print(a.scene, tag, 'K', n, f'inference {t_inf:.2f}s write {t_write:.2f}s')
