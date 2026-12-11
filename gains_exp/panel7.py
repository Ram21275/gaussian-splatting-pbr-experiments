"""Phase 7 highlight panel, patch chosen by the protocol rule (largest baseline specular under envmap12). run_sens.sh panel7.py <out.png>"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from light7 import *
from PIL import ImageDraw

R7 = {s: json.load(open(f"{OUT7}/{s}.json")) for s in ("hotdog", "air_baloons", "chair", "jugs")}; _, scene, pi = max((p["specular"], s, p["patch"]) for s, d in R7.items() for p in d["patches"] if p["included"]); d = R7[scene]
c = Ctx(scene); P.rough_override = None; fit = c.g.env_map; T0 = fit.transform.clone(); l = "envmap12"; c.g.set_envmap(REF[l]); e = c.g.env_map; e.set_transform(T0); s = torch.tensor(d["file_scale"][l], device="cuda")[:, None, None]
p = torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)[pi]; p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda(); tc = c.sc.getTestCameras(); n, ci = max((int((patch_weight(c, tc[i], p["ids"]) > MASK).sum()), i) for i in FIT_CAMS); cam = tc[ci]; m = patch_weight(c, cam, p["ids"]) > MASK; y, ok = ref3(cam)[l]; m = m & ok
def im(v):
    if v is not None: P.ids, P.frame, P.s = p["ids"], p["frame"], torch.tensor(v, dtype=torch.float32, device="cuda")
    c.g.env_map = e
    with torch.no_grad(): z = (lin(c, cam)["render"] * s).clamp(0, 1)
    P.ids = P.frame = P.s = None; c.g.env_map = fit; return z * ok
V = {r["cond"]: r["v"] for r in d["rows"] if r["patch"] == pi and r["tau"] == TAU}; L = [("reference", y * ok), ("GAINS", im(None)), ("fit: capture light", im(V["one16|C"])), ("fit: envmap6", im(V["one16|envmap6"])), ("fit: both", im(V["two|C|envmap6"]))]
q = m.nonzero(); cy, cx = ((q.min(0).values + q.max(0).values) // 2).tolist(); h = int(max((q.max(0).values - q.min(0).values).tolist()) * .75) + 8; cy, cx = min(max(cy, h), 799 - h), min(max(cx, h), 799 - h); enc = lambda w: torch.where(w <= .0031308, 12.92 * w, 1.055 * w.clamp_min(1e-5) ** (1 / 2.4) - .055).clamp(0, 1)
import torch.nn.functional as F
edge = (F.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0) & ~m; tile = lambda w, b=False: F.interpolate((torch.where(edge, torch.tensor([1., 1., 0.], device="cuda")[:, None, None], w) if b else w)[:, cy - h:cy + h, cx - h:cx + h][None], size=(300, 300), mode="nearest")[0]
rows = [torch.cat([tile(enc(w), True) for _, w in L], 2), torch.cat([tile(((w - y * ok).abs() * 4).clamp(0, 1)) for _, w in L], 2)]; out = Image.fromarray((F.pad(torch.cat(rows, 1), (0, 0, 46, 0)).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)); D = ImageDraw.Draw(out)
for k, (t, w) in enumerate(L): D.text((300 * k + 6, 4), t, fill="white"); D.text((300 * k + 6, 22), "patch RMSE %.4f" % float((w - y)[:, m].pow(2).mean().sqrt()) if k else "envmap12 (held out)", fill="white")
out.save(sys.argv[1]); print("panel", scene, "patch", pi, "camera", ci, "pixels", n, [(t, round(float((w - y)[:, m].pow(2).mean().sqrt()), 4)) for t, w in L])
