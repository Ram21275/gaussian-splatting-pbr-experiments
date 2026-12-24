"""figures.py <scene> : image comparisons of the 10% rollouts (added after the results, on request; no score changes)."""
import sys, numpy as np, torch
H = __file__.rsplit('/', 1)[0]; sys.path[:0] = [f'{H}/../s9', f'{H}/../s7']
from evaluate import sheet, u8, L
ARMS = ('official', 'analytic', 'ridge', 'mlp', 'ridge_eps', 'mlp_eps')

@torch.no_grad()
def main(scene):
    sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te = sc.getTestCameras(); del g0; torch.cuda.empty_cache()
    dense = torch.load(f'{L.S1}/runs/{scene}/dense_test_renders.pt', weights_only=True); R = {}
    for arm in ARMS:
        g = s1.GaussianModel(a.sh_degree); g.load_ply(f'{L.S1}/mrank/{scene}/roll_0.1/{arm}/point_cloud.ply')
        R[arm] = [s1.rend(g, c).cpu() for c in te]; del g; torch.cuda.empty_cache()
    photo = [c.original_image[:3].cpu().clamp(0, 1) for c in te]; ref = [x.float().clamp(0, 1) for x in dense]
    err = lambda arm, v: (R[arm][v] - photo[v]).abs().mean(0)
    mse = np.array([float(((R['ridge'][v] - photo[v]) ** 2).mean() / ((R['official'][v] - photo[v]) ** 2).mean()) for v in range(len(te))])
    med = int(np.argsort(mse)[len(mse) // 2]); cols = lambda v: [photo[v], ref[v]] + [R[x][v] for x in ARMS]
    labels = ['photo', 'dense', 'official', 'analytic', 'ridge', 'MLP', 'ridge small offset', 'MLP small offset']
    sheet([(f'test view {te[med].image_name} (median ridge vs official)', [u8(x) for x in cols(med)])], labels, f'{H}/results/full_{scene}.png', 360)
    pool = lambda x: torch.nn.functional.avg_pool2d(x[None, None], 128, 32)[0, 0]
    def pick(f, views):
        v = max(views, key=lambda v: float(pool(f(v)).max())); m = pool(f(v)); i = int(m.argmax()); return v, i // m.shape[1] * 32, i % m.shape[1] * 32
    def edges(v):
        Y = photo[v].mean(0); g = torch.zeros_like(Y); g[:, 1:] += (Y[:, 1:] - Y[:, :-1]).abs(); g[1:] += (Y[1:] - Y[:-1]).abs(); return g
    picks = [('thin structure', pick(edges, [med])), ('ridge better than official', pick(lambda v: err('official', v) - err('ridge', v), range(len(te)))),
             ('ridge worse than official', pick(lambda v: err('ridge', v) - err('official', v), range(len(te))))]
    sheet([(f'{c}: {te[v].image_name} y={y} x={x}', [u8(im[:, y:y + 128, x:x + 128]) for im in cols(v)]) for c, (v, y, x) in picks],
          labels, f'{H}/results/crops_{scene}.png', 256)

if __name__ == '__main__': main(sys.argv[1])
