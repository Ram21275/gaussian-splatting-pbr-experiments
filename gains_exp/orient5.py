"""Is the official relighting environment turned the wrong way? Run from the GAINS clone: run_sens.sh orient5.py <scene>

Baseline full-object error at the test-score cameras against yaw (10 degree steps) and left-right mirroring, for learned and
ground-truth materials, and for the official and the linear HDR light."""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from diag5 import *

scene = sys.argv[1]; c = Ctx(scene); fit = c.g.env_map; tc = c.sc.getTestCameras(); cams = [tc[i] for i in TEST_CAMS]; P.rough_override = None; base = baselines(c, cams); G = gt_maps(cams, base); out = {}
for l, path in REF.items():
    c.g.set_envmap(path); off = c.g.env_map; gt = [reference(cam, l) for cam in cams]; T0 = off.transform.clone()
    for ln, env in (("official", off), ("linear", linear_env(path, off))):
        for mn, maps in (("learned", None), ("gt_mat", G)):
            for mir in (1., -1.):
                r = []
                for deg in range(0, 360, 10):
                    t = math.radians(deg); R = torch.tensor([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]], device="cuda", dtype=torch.float32)
                    env.set_transform(R @ torch.diag(torch.tensor([mir, 1., 1.], device="cuda")) @ T0); r.append(object_error(cams, base, gt, env, maps)["aligned"])
                i = int(np.argmin(r)); out[f"{l}|{ln}|{mn}|{int(mir)}"] = r; print(scene, l, f"{ln:8s} {mn:7s} mirror {mir:+.0f}: as shipped {r[0]:.4f}  at 270 {r[27]:.4f}  best {r[i]:.4f} at {10*i}", flush=True)
json.dump(out, open(f"{OUT5}/{scene}_orient.json", "w"))
