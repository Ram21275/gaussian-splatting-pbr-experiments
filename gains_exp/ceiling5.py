"""Exploratory, added after the primary Phase 5 result. Seven-coordinate oracle fitted to BOTH reference lights at once and scored at
other cameras under the same two lights: the most a patch shift can explain, not a held-out-light result.
Run from the GAINS clone: run_sens.sh ceiling5.py <scene>"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from oracle5 import *


class Both(Fitter):
    def cost(s, S, light): return np.sqrt(np.mean([(Fitter.cost(s, S, l) / s.z[l]) ** 2 for l in REF], 0))      # each light relative to its baseline


scene = sys.argv[1]; c = Ctx(scene); envs = {"fitted": c.g.env_map}; P.rough_override = None
for l, p in REF.items(): c.g.set_envmap(p); envs[l] = c.g.env_map; envs[l].set_transform(envs["fitted"].transform)
c.g.env_map = envs["fitted"]; tc = c.sc.getTestCameras(); S = {"fit": [tc[i] for i in FIT_CAMS], "test": [tc[i] for i in TEST_CAMS]}
base = {"cap": baselines(c, c.cams), **{k: baselines(c, v) for k, v in S.items()}}; gt = {k: {l: [reference(cam, l) for cam in v] for l in REF} for k, v in S.items()}
sc = {k: {l: alignment(c, v, gt[k][l], envs[l]) for l in REF} for k, v in S.items()}; rows = []
for pi, p in enumerate(torch.load(f"{OUT}/{scene}_patches.pt", weights_only=False)):
    p["ids"], p["frame"] = p["ids"].cuda(), p["frame"].cuda(); rng = np.random.default_rng(4000 + pi)
    with torch.no_grad(): cap = PixelSet(c, p, c.cams, base["cap"]); fit, test = (PixelSet(c, p, S[k], base[k], gt[k]) for k in ("fit", "test"))
    F = Both(cap, fit, envs, sc["fit"]); Z = np.zeros(7); F.z = {l: Fitter.cost(F, Z, l)[0] for l in REF}
    for tau in (TAU, .02, None):
        b = min((F.cem(Z, tau, None, rng) for _ in range(2)), key=lambda v: F.cost(v, None)[0])
        rows.append(dict(scene=scene, patch=pi, tau=tau, v=b.tolist(), capture=float(F.capture(b)[0]), fit=1 - float(F.cost(b, None)[0]), **{l: 1 - float(test.loss(envs[l], b, test.gt[l], sc["test"][l])[0] / test.loss(envs[l], Z, test.gt[l], sc["test"][l])[0]) for l in REF}))
json.dump(rows, open(f"{OUT5}/{scene}_ceiling.json", "w")); print("saved", scene)
