"""fig_full.py <scene>: splat-retention map (count C - count A) and the three frozen crops (protocol.md section 9, Figures)."""
import sys, os, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L
sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W_, ST = 128, 32

def windows(x):
    """mean of x over every 128x128 window at stride 32 -> (values (ny,nx), ys, xs)"""
    t = torch.as_tensor(x)[None, None].float(); v = torch.nn.functional.avg_pool2d(t, W_, ST)[0, 0].numpy()
    return v, np.arange(v.shape[0]) * ST, np.arange(v.shape[1]) * ST

@torch.no_grad()
def main(scene):
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te, tr = sc.getTestCameras(), sc.getTrainCameras(); del g0; torch.cuda.empty_cache()
    D = f'{L.AMP}/{scene}/full'; ev = json.load(open(f'{D}/eval.json')); M = torch.load(f'{D}/edge_masks.pt')
    # retention map
    Cc = torch.stack([c.camera_center for c in tr]).cpu().numpy(); Cc = Cc - Cc.mean(0); ax = np.linalg.svd(Cc, full_matrices=False)[2][:2]
    P = {k: L.read_ply(f'{D}/{k}/point_cloud.ply')[1] @ ax.T for k in ('official', 'C')}
    lo, hi = np.percentile(P['official'], 1, 0), np.percentile(P['official'], 99, 0)
    hist = {k: np.histogram2d(v[:, 0], v[:, 1], 128, [[lo[0], hi[0]], [lo[1], hi[1]]])[0] for k, v in P.items()}
    diff = hist['C'] - hist['official']
    # renders
    G = {}
    for k in ('official', 'B', 'C'):
        g = s1.GaussianModel(a.sh_degree); g.load_ply(f'{D}/{k}/point_cloud.ply'); G[k] = g
    err = lambda k, c: (s1.rend(G[k], c) - c.original_image[:3].cuda().clamp(0, 1)).abs().mean(0).cpu().numpy()
    best = (-1e9, None); succ = (1e9, None)
    for vi, c in enumerate(te):
        v, ys, xs = windows(err('C', c) - err('official', c)); i = np.unravel_index(np.argmax(v), v.shape); j = np.unravel_index(np.argmin(v), v.shape)
        if v[i] > best[0]: best = (float(v[i]), (vi, int(ys[i[0]]), int(xs[i[1]])))
        if v[j] < succ[0]: succ = (float(v[j]), (vi, int(ys[j[0]]), int(xs[j[1]])))
    dl = [x['lpips'] - y['lpips'] for x, y in zip(ev['arms']['C']['per_view'], ev['arms']['official']['per_view'])]
    vm = int(np.argsort(dl, kind='stable')[len(dl) // 2]); v, ys, xs = windows(M[vm].numpy().astype(float)); i = np.unravel_index(np.argmin(v), v.shape)
    crops = dict(failure=(best[1], best[0]), smooth=((vm, int(ys[i[0]]), int(xs[i[1]])), None), success=(succ[1], succ[0]))
    fig, axs = plt.subplots(4, 5, figsize=(17, 13))
    lim = np.abs(diff).max(); im = axs[0, 0].imshow(diff.T, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim)
    axs[0, 0].set_title('final splats: count(C) − count(A)\n(red: C kept more; blue: extra merges)', fontsize=9); plt.colorbar(im, ax=axs[0, 0], fraction=0.046)
    for k in range(1, 5): axs[0, k].axis('off')
    axs[0, 1].text(0, 0.5, f'{scene}\nretention plane: top-2 principal axes\nof training camera centres', fontsize=10)
    meta = {}
    for r, (name, ((vi, y, x), val)) in enumerate(crops.items(), 1):
        c = te[vi]; gt = c.original_image[:3].clamp(0, 1).permute(1, 2, 0).numpy()[y:y + W_, x:x + W_]
        ims = [('photo', gt)] + [(k, s1.rend(G[k], c).permute(1, 2, 0).cpu().numpy()[y:y + W_, x:x + W_]) for k in ('official', 'B', 'C')]
        dmap = (err('C', c) - err('official', c))[y:y + W_, x:x + W_]
        for k, (t, img) in enumerate(ims): axs[r, k].imshow(np.clip(img, 0, 1)); axs[r, k].set_title(f'{name}: {t}' if k else f'{name}: photo {c.image_name} ({y},{x})', fontsize=8); axs[r, k].axis('off')
        l = max(abs(dmap).max(), 1e-6); axs[r, 4].imshow(dmap, cmap='RdBu_r', vmin=-l, vmax=l); axs[r, 4].set_title('err C − err A (red: C worse)', fontsize=8); axs[r, 4].axis('off')
        meta[name] = dict(view=c.image_name, y=y, x=x, mean_err_diff=float(dmap.mean()), selection_value=val)
    fig.tight_layout(); out = f'{H}/results/fig_{scene}.png'; fig.savefig(out, dpi=80)
    json.dump(dict(crops=meta, retention=dict(cells_C_more=int((diff > 0).sum()), cells_C_fewer=int((diff < 0).sum()), max_abs=float(lim))),
              open(f'{H}/results/fig_{scene}.json', 'w'), indent=1); print(scene, meta)

if __name__ == '__main__': main(sys.argv[1])
