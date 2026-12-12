"""time_dev.py <dev scene>: times the refinement-path steps that Stage 1 did not record for the development scenes
(dense PLY -> GPU, rendering the training-camera targets, merged PLY -> GPU, exporting a K-splat PLY), with the same code as
s1.py base/refine. No training. Writes runs2/dev_timing/<scene>.json. Run only when no Stage 2 job is using the GPU."""
import sys, os, time, json, torch
sys.path.insert(0, '/media/kavinder/hdd3/RAM/compress_stage1'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s1
from common import R2, dump
from scene.gaussian_model import GaussianModel
s = sys.argv[1]; out = f'{R2}/dev_timing/{s}.json'
a, g, sc = s1.load_scene(s); tr = sc.getTrainCameras()
torch.zeros(1, device='cuda'); torch.cuda.synchronize()
G_ply = f'{s1.MODELS}/{s}/point_cloud/iteration_30000/point_cloud.ply'; A_ply = f'{s1.OUT}/{s}/A_0.1/point_cloud.ply'
t = time.time(); g2 = GaussianModel(a.sh_degree); g2.load_ply(G_ply); torch.cuda.synchronize(); dense_load = time.time() - t; del g2
t = time.time(); T = torch.stack([s1.rend(g, c).half().cpu() for c in tr]); torch.cuda.synchronize(); dense_render = time.time() - t; del T
t = time.time(); gA = GaussianModel(a.sh_degree); gA.load_ply(A_ply); torch.cuda.synchronize(); A_load = time.time() - t
p = f'{R2}/dev_timing/tmp_{s}/point_cloud.ply'; os.makedirs(os.path.dirname(p), exist_ok=True)
t = time.time(); gA.save_ply(p); export = time.time() - t; os.remove(p); os.rmdir(os.path.dirname(p))
dump(out, dict(scene=s, dense_load_s=dense_load, dense_render_s=dense_render, A_load_s=A_load, export_s=export, n_train=len(tr),
               note='measured after the grid, GPU shared with other users\' jobs'))
print(s, dense_load, dense_render, A_load, export)
