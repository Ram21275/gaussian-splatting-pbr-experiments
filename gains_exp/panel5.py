"""Phase 5 fixed-view panel: all patch corrections applied together. Run from the GAINS clone: run_sens.sh panel5.py <scene>
Fixed before looking: test camera 59, test light envmap12 (coefficients fitted on envmap6), k = 2, tolerance 0.005, native orientation.
With "combine" instead of a scene, stacks the saved rows into one figure."""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
CAM, FITL, TESTL, K = 59, "envmap6", "envmap12", 2
COLS = ["baseline", "normal-only", "joint", "ground truth", "|normal-only - baseline| x10", "|joint - baseline| x10", "|baseline - ground truth| x3"]
DST = "/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase5/"
if sys.argv[1] == "combine":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
    S = ["hotdog", "air_baloons", "chair", "jugs"]; X = [np.load(DST + f"panel_{s}.npz") for s in S]; f, a = plt.subplots(4, 7, figsize=(21, 12.4))
    for i, (s, x) in enumerate(zip(S, X)):
        for j, t in enumerate(COLS):
            a[i, j].imshow(x["im"][j]); a[i, j].set_xticks([]); a[i, j].set_yticks([]); a[i, j].set_title(t if i == 0 else "", fontsize=12)
            if j < 3: a[i, j].set_xlabel("patch RMSE %.4f | object RMSE %.4f" % tuple(x["err"][j]), fontsize=9)
        a[i, 0].set_ylabel(s, fontsize=13)
    f.suptitle("Relit by held-out envmap12, test camera 59. Corrections fitted on envmap6, 2 directions per patch, captured-view tolerance 0.005. Errors in linear RGB, official alignment.", fontsize=12)
    f.tight_layout(); f.savefig(sys.argv[2], dpi=75); sys.exit()
from oracle5 import *

scene = sys.argv[1]; c = Ctx(scene); fit = c.g.env_map; c.g.set_envmap(REF[TESTL]); env = c.g.env_map; env.set_transform(fit.transform); c.g.env_map = fit; P.rough_override = None
r = json.load(open(f"{OUT5}/{scene}_native.json")); ps = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False); cam = c.sc.getTestCameras()[CAM]; assert f"{CAM:03d}_" in cam.image_path
f0, rn, al, _ = baselines(c, [cam])[0]; y, m = reference(cam, TESTL); scale = torch.tensor(r["scales"]["test"][TESTL], device="cuda"); H, W = m.shape; out, pm = [], torch.zeros(H, W, device="cuda")
enc = lambda x: GR.linear_to_srgb(x.clamp(0, 1)).clamp(0, 1)
with torch.no_grad():
    for meth in (None, "RA-N", "RA-J"):
        F = torch.zeros(len(c.g.get_xyz), 8, device="cuda"); n = torch.zeros(len(F), 1, device="cuda")
        for q in r["rows"]:
            if meth and (q["method"], q["k"], q["tau"], q["fit_light"]) == (meth, K, TAU, FITL):
                p = {k: ps[q["patch"]][k].cuda() for k in ("ids", "frame")}; F[p["ids"]] += dfeat(c, p, cam, torch.tensor([q["v"]], dtype=torch.float32, device="cuda"))[0][0]; n[p["ids"]] += 1
                if meth == "RA-N": pm = torch.maximum(pm, patch_weight(c, cam, p["ids"]))
        f = f0 + (raster_features(c, cam, F / n.clamp_min(1)) if meth else 0); z = shade(env, f.reshape(8, -1).T[None], rn.reshape(3, -1).T, al.reshape(1, -1).T, cam.rays_d.reshape(-1, 3))[0].T.reshape(3, H, W)
        out.append((z * scale[:, None, None]).clamp(0, 1) * m)
    y = y * m; e = lambda z, k: float((z - y)[:, k].pow(2).mean().sqrt()); err = [(e(z, m & (pm > .5)), e(z, m)) for z in out]
    im = [enc(x) for x in (*out, y)] + [((out[1] - out[0]).abs() * 10).clamp(0, 1), ((out[2] - out[0]).abs() * 10).clamp(0, 1), ((out[0] - y).abs() * 3).clamp(0, 1)]
ys, xs = torch.nonzero(m, as_tuple=True); b = [int(v) for v in (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)]
np.savez(DST + f"panel_{scene}.npz", im=np.stack([(x[:, b[0]:b[1], b[2]:b[3]].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in im]), err=np.array(err)); print(scene, np.round(err, 5).tolist())
