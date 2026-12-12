"""prep.py <scene> [--target]: per-scene cache for Stage 2 -> runs2/cache/<scene>.pt (skipped if it exists).
Holds A_K params (from runs/<scene>/A_0.1), dense G_N params, neighbour indices (A->dense k=16, A->A k=8, self excluded),
the scene median log-scale, and with --target (development scenes only) the B_K params from Stage 1 refinement (ckpt_5000).
Timings of the camera-free steps are stored for the end-to-end time."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.spatial import cKDTree

def main(scene, target):
    out = f'{S1}/runs2/cache/{scene}.pt'
    if os.path.exists(out): print('exists', out); return
    A_ply = f'{S1}/runs/{scene}/A_0.1/point_cloud.ply'; G_ply = f'{S1}/data/models/{scene}/point_cloud/iteration_30000/point_cloud.ply'
    t0 = time.time(); PG = read_params(G_ply); t_load_dense = time.time() - t0
    t0 = time.time(); PA = read_params(A_ply); t_load_A = time.time() - t0
    assert np.isfinite(PA).all() and np.isfinite(PG).all()
    t0 = time.time()
    _, idd = cKDTree(PG[:, :3]).query(PA[:, :3], k=K_DENSE, workers=-1)
    _, ida = cKDTree(PA[:, :3]).query(PA[:, :3], k=K_MERGED + 1, workers=-1); ida = ida[:, 1:]
    t_knn = time.time() - t0
    c = dict(scene=scene, A=torch.from_numpy(PA), G=torch.from_numpy(PG), idx_dense=torch.from_numpy(idd.astype(np.int64)),
             idx_merged=torch.from_numpy(ida.astype(np.int64)), med_logscale=float(np.median(PA[:, 3:6])),
             times=dict(load_dense=t_load_dense, load_A=t_load_A, knn=t_knn), A_ply=A_ply)
    if target:
        PB = read_params(f'{S1}/runs/{scene}/B_0.1/ckpt_5000/point_cloud.ply'); assert PB.shape == PA.shape
        # B was written by the official GaussianModel loaded from A, so rows correspond; check that they do
        dx = np.linalg.norm(PB[:, :3] - PA[:, :3], axis=1); s = np.exp(PA[:, 3:6].mean(1))
        print('B-A position shift / splat scale: median %.3f, 99%% %.3f' % (np.median(dx / s), np.percentile(dx / s, 99)))
        assert np.median(dx / s) < 5, 'rows of A and B do not correspond'
        c['B'] = torch.from_numpy(PB)
    os.makedirs(os.path.dirname(out), exist_ok=True); torch.save(c, out + '.tmp'); os.replace(out + '.tmp', out)
    print(scene, 'K', len(PA), 'N', len(PG), c['times'])

if __name__ == '__main__':
    main(sys.argv[1], '--target' in sys.argv)
