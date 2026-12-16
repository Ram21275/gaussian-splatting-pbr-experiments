"""eval_full.py <scene>: independent reload checks and held-out scores for every full-scene arm (protocol.md section 9)."""
import sys, os, json, hashlib, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import mlib as L
sys.path.insert(0, f'{L.S1}/s3'); from alib import s1_cpu_images
from plyfile import PlyData
ARMS = ('official', 'B', 'C', 'Calpha')

def edge_masks(te, path):
    if os.path.exists(path): return torch.load(path)
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device='cuda')[None, None]; ky = kx.transpose(2, 3)
    M = []
    for c in te:
        I = c.original_image[:3].cuda().clamp(0, 1); Y = (0.299 * I[0] + 0.587 * I[1] + 0.114 * I[2])[None, None]
        Yp = torch.nn.functional.pad(Y, (1, 1, 1, 1), mode='replicate')
        g = torch.sqrt(torch.nn.functional.conv2d(Yp, kx) ** 2 + torch.nn.functional.conv2d(Yp, ky) ** 2)[0, 0]
        M.append((g >= torch.quantile(g.flatten(), 0.9)).cpu())
    torch.save(M, path); return M

def check_file(p, ref, K):
    a, b = PlyData.read(p)['vertex'], PlyData.read(ref)['vertex']
    names = [(pr.name, pr.val_dtype) for pr in a.properties]; rnames = [(pr.name, pr.val_dtype) for pr in b.properties]
    d = a.data; fin = all(np.isfinite(d[n]).all() for n in d.dtype.names)
    return dict(count=int(a.count), count_ok=int(a.count) == K, layout_identical=names == rnames, all_float32=all(t in ('f4', 'float', 'float32') for _, t in names),
                bytes=os.path.getsize(p), bytes_equal_official=os.path.getsize(p) == os.path.getsize(ref), finite=bool(fin), n_props=len(names))

@torch.no_grad()
def main(scene):
    s1 = s1_cpu_images(); a, g0, sc = s1.load_scene(scene); te = sc.getTestCameras(); del g0; torch.cuda.empty_cache()
    from lpipsPyTorch.modules.lpips import LPIPS
    lp = LPIPS('vgg', '0.1').cuda().eval(); D = f'{L.AMP}/{scene}/full'
    mp = f'{D}/edge_masks.pt'; M = edge_masks(te, mp)
    msha = hashlib.sha256(b''.join(np.packbits(m.numpy()).tobytes() for m in M)).hexdigest()
    K = json.load(open(f'{L.S1}/runs/{scene}/A_0.1/merge.json'))['K_target']; ref = L.official_ply(scene); out = dict(scene=scene, mask_sha=msha, arms={})
    for arm in ARMS:
        p = f'{D}/{arm}/point_cloud.ply'; chk = check_file(p, ref, K); chk['sha'] = L.sha(p)
        g = s1.GaussianModel(a.sh_degree); g.load_ply(p); assert g.get_xyz.shape[0] == K
        per = []
        for c, m in zip(te, M):
            im = s1.rend(g, c); gt = c.original_image[:3].cuda().clamp(0, 1); e = (im - gt).abs().sum(0); m = m.cuda()
            per.append(dict(cam=c.image_name, psnr=float(s1.psnr(im[None], gt[None]).item()), lpips=float(lp(im[None], gt[None]).item()),
                            mae_edge=float((e * m).sum() / (3 * m.sum())), mae_off=float((e * ~m).sum() / (3 * (~m).sum()))))
        out['arms'][arm] = dict(check=chk, **{k: float(np.mean([x[k] for x in per])) for k in ('psnr', 'lpips', 'mae_edge', 'mae_off')}, per_view=per)
        print(scene, arm, {k: round(out['arms'][arm][k], 5) for k in ('psnr', 'lpips', 'mae_edge', 'mae_off')}, chk, flush=True)
        del g; torch.cuda.empty_cache()
    json.dump(out, open(f'{D}/eval.json', 'w'), indent=1)

if __name__ == '__main__': main(sys.argv[1])
