"""eval2.py <scene> <ply> [<ply> ...]: held-out-photo PSNR / LPIPS (and PSNR vs dense renders) for each PLY, with the
Stage 1 renderer, split and metrics. Writes eval.json next to each PLY; skips PLYs already evaluated."""
import sys, os, json, torch
sys.path.insert(0, '/media/kavinder/hdd3/RAM/compress_stage1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1
from common import dump
from plyfile import PlyData

scene, plys = sys.argv[1], sys.argv[2:]
ref = f'{s1.OUT}/{scene}/dense_test_renders.pt'; R = torch.load(ref) if os.path.exists(ref) else None
for p in plys:
    o = os.path.join(os.path.dirname(p), 'eval.json')
    if os.path.exists(o):
        d = json.load(open(o))
        if d.get('ply') != p or d.get('n') != PlyData.read(p)['vertex'].count or os.path.getmtime(p) > os.path.getmtime(o):
            sys.exit(f'{o} does not belong to the current {p}; remove it deliberately')
        print('exists, verified', o); continue
    a, g, sc = s1.load_scene(scene, ply=p); te = sc.getTestCameras(); n = g.get_xyz.shape[0]
    assert n == PlyData.read(p)['vertex'].count
    m, per = s1.metrics(g, te, R)
    dump(o, dict(scene=scene, ply=p, n=n, **m, per_cam=per)); print(scene, p, n, {k: v for k, v in m.items()})
    del g, sc; torch.cuda.empty_cache()
