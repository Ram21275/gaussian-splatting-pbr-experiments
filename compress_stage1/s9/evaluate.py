"""evaluate.py <scene> <frac> : held-out scores, drift/overlap, and image comparisons for arms A-D (protocol.md)."""
import sys, os, json, numpy as np, torch
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from fuse import *
from scipy.spatial import cKDTree

ARMS = ('A', 'B', 'C', 'D')

def drift(ply):
    _, mu, op, sc, q, sh, _ = L.read_ply(ply)
    idx = np.sort(np.random.default_rng(SEED).choice(len(mu), min(100_000, len(mu)), replace=False))
    _, nb = cKDTree(mu).query(mu[idx], k=17, workers=-1); nb = nb[:, 1:]
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device='cuda').double()
    def cov(i): R = rot(t(q[i])); return (R * (t(sc[i]) ** 2 + 1e-8)[:, None, :]) @ R.transpose(1, 2)
    Si = cov(idx); count = torch.zeros(len(idx), device='cuda')
    for k in range(16):
        d = t(mu[nb[:, k]] - mu[idx]); count += ((d * torch.linalg.solve(Si + cov(nb[:, k]), d)).sum(1) < 1)
    return dict(overlap=float(count.mean()), alpha_gt_099=float((op > 0.99).mean()), median_log_scale=float(np.median(np.log(sc))),
                implied_mass=float(((2 * math.pi) ** 1.5 * op.astype(np.float64) * sc.astype(np.float64).prod(1)).sum()))

def u8(im): return Image.fromarray((im.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))

def sheet(rows, labels, path, cell_w):
    """rows of equal-size tiles with a header line of column labels and a caption per row"""
    w, h = rows[0][1][0].size; s = cell_w / w; hh = int(h * s); out = Image.new('RGB', (cell_w * len(labels), 18 + (hh + 18) * len(rows)), 'white')
    d = ImageDraw.Draw(out)
    for c, l in enumerate(labels): d.text((c * cell_w + 4, 3), l, fill='black')
    for r, (cap, tiles) in enumerate(rows):
        y = 18 + r * (hh + 18); d.text((4, y + 3), cap, fill='black')
        for c, t in enumerate(tiles): out.paste(t.resize((cell_w, hh), Image.NEAREST if s >= 1 else Image.LANCZOS), (c * cell_w, y + 18))
    out.save(path)

@torch.no_grad()
def main(scene, frac):
    sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te = sc.getTestCameras(); del g0; torch.cuda.empty_cache()
    from lpipsPyTorch.modules.lpips import LPIPS
    lp = LPIPS('vgg', '0.1').cuda().eval(); dense = torch.load(f'{L.S1}/runs/{scene}/dense_test_renders.pt', weights_only=True)
    base = f'{D}/{scene}/roll_{frac}'; out = {}; renders = {}
    for arm in ARMS:
        p = f'{base}/{arm}/point_cloud.ply'
        g = s1.GaussianModel(a.sh_degree); g.load_ply(p); assert g.get_xyz.shape[0] == s1.count_ply(p); per = []; renders[arm] = []
        for c, ref in zip(te, dense):
            im = s1.rend(g, c); gt = c.original_image[:3].cuda().clamp(0, 1); renders[arm].append(im.cpu())
            per.append(dict(cam=c.image_name, psnr=float(s1.psnr(im[None], gt[None]).item()), lpips=float(lp(im[None], gt[None]).item()),
                            psnr_dense=float(s1.psnr(im[None], ref.cuda().float()[None]).item())))
        del g; torch.cuda.empty_cache()
        out[arm] = dict(per_view=per, drift=drift(p), **{k: float(np.mean([x[k] for x in per])) for k in ('psnr', 'lpips', 'psnr_dense')})
        print(scene, frac, arm, {k: round(out[arm][k], 4) for k in ('psnr', 'lpips', 'psnr_dense')}, {k: round(v, 4) for k, v in out[arm]['drift'].items()}, flush=True)

    # image comparisons
    photo = [c.original_image[:3].cpu().clamp(0, 1) for c in te]; ref = [x.float().clamp(0, 1) for x in dense]
    diff = np.array([x['psnr'] - y['psnr'] for x, y in zip(out['C']['per_view'], out['B']['per_view'])])
    med = int(np.argsort(diff)[len(diff) // 2]); cols = lambda v: [photo[v], ref[v]] + [renders[x][v] for x in ARMS]
    labels = ['photo', 'dense', 'A official', 'B binary', 'C multiway', 'D more KNN']
    sheet([(f'test view {te[med].image_name} (median C-B)', [u8(x) for x in cols(med)])], labels, f'{D}/{scene}/full_{frac}.png', 420)
    pool = lambda x: torch.nn.functional.avg_pool2d(x[None, None], 128, 32)[0, 0]
    def pick(score_of_view, views):
        best = max(((float(pool(score_of_view(v)).max()), v) for v in views), key=lambda t: t[0])[1]
        m = pool(score_of_view(best)); i = int(m.argmax()); return best, i // m.shape[1] * 32, i % m.shape[1] * 32
    def edges(v):
        Y = photo[v].mean(0); gx = torch.zeros_like(Y); gx[:, 1:] += (Y[:, 1:] - Y[:, :-1]).abs(); gx[1:] += (Y[1:] - Y[:-1]).abs(); return gx
    err = lambda arm, v: (renders[arm][v] - photo[v]).abs().mean(0)
    picks = [('thin structure', pick(edges, [med])),
             ('C better than B', pick(lambda v: err('B', v) - err('C', v), range(len(te)))),
             ('C worse than B', pick(lambda v: err('C', v) - err('B', v), range(len(te))))]
    rows = [(f'{cap}: {te[v].image_name} y={y} x={x}', [u8(im[:, y:y + 128, x:x + 128]) for im in cols(v)]) for cap, (v, y, x) in picks]
    sheet(rows, labels, f'{D}/{scene}/crops_{frac}.png', 256)
    json.dump(out, open(f'{D}/{scene}/eval_{frac}.json', 'w'), indent=1)

if __name__ == '__main__': main(sys.argv[1], float(sys.argv[2]))
