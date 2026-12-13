"""eval_assign.py <scene>: held-out PSNR / LPIPS-VGG of the searched PLY (fixed endpoint, R = 100), same evaluator as Stage 1
(s1.metrics, LLFF hold test cameras). Verifies K after a fresh load_ply. Writes assign/<scene>/search/eval.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alib import *
import torch
scene = sys.argv[1]; D = f'{AROOT}/{scene}'; s1 = s1_cpu_images()
res = json.load(open(f'{D}/search/result.json')); assert res['config']['rounds'] == 100 and len(res['round_log']) == 100
torch.cuda.reset_peak_memory_stats(); t = time.time()
a, g, sc = s1.load_scene(scene, ply=f'{D}/search/point_cloud.ply'); te = sc.getTestCameras()
K_reload = int(g.get_xyz.shape[0]); assert K_reload == res['K']
m, per = s1.metrics(g, te)
A = json.load(open(f'{S1}/runs/{scene}/eval_0.1.json'))['A']
out = dict(scene=scene, K=res['K'], K_reload=K_reload, n_test=len(te), psnr=m['psnr'], lpips=m['lpips'],
           nanogs_psnr=A['psnr'], nanogs_lpips=A['lpips'], d_psnr=m['psnr'] - A['psnr'], d_lpips=m['lpips'] - A['lpips'],
           eval_s=time.time() - t, eval_peak_GB=torch.cuda.max_memory_allocated() / 1e9)
json.dump(dict(out, eval_per_cam=per), open(f'{D}/search/eval.json', 'w'), indent=1); print(json.dumps(out, indent=1))
