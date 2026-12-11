"""Phase 6 residual picture: reference image, reference integrator, GAINS, for one camera. run_sens.sh resid6.py <scene> <camera>"""
import sys, os; sys.path.insert(0, "/home/kavinder/RAM/gaussian-splatting/gains_exp"); sys.path.insert(0, os.getcwd())
from decomp6 import *
scene, i = sys.argv[1], int(sys.argv[2]); torch.manual_seed(0); c = Ctx(scene); cam = c.sc.getTestCameras()[i]; T0 = c.g.env_map.transform.clone(); fit = c.g.env_map; base = baselines(c, [cam]); G = gt_maps([cam], base)[0]; mesh, g, all6 = load_geometry(scene); envs = {l: Env(read_env(p)) for l, p in REF.items()}
bake = Bake(mesh, scene, g, [(j, q) for j, q in all6.items() if j not in SCORE][::4]); baked = bake.run(envs); rows = []; f0, rn, al, _ = base[0]
for l, p in REF.items():
    c.g.set_envmap(p); e = c.g.env_map; e.set_transform(T0); c.g.env_map = fit; y, m = reference(cam, l); m = m.clone(); m[1::2] = False; m[:, 1::2] = False; x, v, ns, nm, ok = surface(mesh, g, all6[i], m); ok = ok & True; A = al[:, m].T.clamp_min(1e-6)
    z = integrate(mesh, x, v, {"n": ns}, {"m": (G[2:5, m].T / A, (G[1:2, m].T / A).clamp(0, 1), A * 0)}, list(envs.values()), envs, baked, bake.eps, nm)["n", "m", l, 2]; f = f0[:, m].T.clone(); f[:, 5:] = 0; h = shade(e, f[None], rn[:, m].T, al[:, m].T, cam.rays_d[m])[0]; t = y[:, m].T; q = m[::2, ::2].nonzero(); im = []
    for w in (t, z * (t / z.clamp_min(1e-6)).median(0).values, h * (t / h.clamp_min(1e-6)).median(0).values): I = torch.zeros(400, 400, 3, device="cuda"); I[q[:, 0], q[:, 1]] = w.clamp(0, 1); im.append(I)
    r = [((a - im[0]).abs() * 4).clamp(0, 1) for a in im[1:]]; enc = lambda w: torch.where(w <= .0031308, 12.92 * w, 1.055 * w.clamp_min(1e-5) ** (1 / 2.4) - .055); rows.append(torch.cat([enc(w) for w in im] + r, 1)); print(l, "integrator %.4f GAINS %.4f" % tuple(float((a - im[0])[m[::2, ::2]].pow(2).mean().sqrt()) for a in im[1:]), "scale", (t / z.clamp_min(1e-6)).median(0).values.tolist())
Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT6}/{scene}_resid_{i:03d}.png")
