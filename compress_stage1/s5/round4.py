"""round4.py <scene> --method single|pair [--P 4 --S 4 --kc 8 --seed 0]: training-view-aware floor/ceil rounding on the fixed
strongest 4-bit grid (q4/<scene>/clip.json). Model: rendered colour is linear in the SH coefficients, so for a coefficient
perturbation d the change of 0.5*sum_cams sum_pix (render - target)^2 is g.d + 0.5 d'Hd, g = exact gradient at A*, H = J'J.
For splats i, j and colour channel c: H_ij,c = sum_cams Om_ij,cam * m_ic m_jc * Y_i Y_j' where Om_ij,cam = sum_pix w_i w_j (alpha-
blending weights), m = colour-not-clamped mask, Y = 16 SH basis values of the view direction. Om is estimated with Rademacher
probes through the official rasterizer (grad of <z, render> w.r.t. per-splat colour), P backward passes x 3 channels per camera,
two independent probe passes. Both methods use the same probes (Om_ii from both passes) and the same number of coordinate
updates: single = S sweeps over each splat's 16 binary floor/ceil choices per channel with its own block H_ii; pair = splats
matched by normalised pixel overlap (pass 1, among kNN-k_c neighbours, greedy disjoint), then S sweeps over the pair's 32 choices
with blocks H_ii, H_jj and the cross block H_ij (pass 2); unmatched splats are solved as single. Start = nearest rounding.
-> q4/<scene>/round_<method>/{codes.npy, round.json}"""
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from q4lib import *
from alib import grad59
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--method', choices=['single', 'pair'], required=True)
ap.add_argument('--P', type=int, default=4); ap.add_argument('--S', type=int, default=4); ap.add_argument('--kc', type=int, default=8)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); a = ap.parse_args()
import torch
from utils.sh_utils import eval_sh
from nanogs.simplification import knn_indices, knn_undirected_edges, greedy_pairs_from_edges
out = a.out or f'{Q4}/{a.scene}/round_{a.method}'; os.makedirs(out, exist_ok=True)
raw0, rawS = load(a.scene); A = rawS[:, 11:]; K = A.shape[0]; tr = Trainer(a.scene, raw0); cams = tr.tr; nc = len(cams)
cj = json.load(open(f'{Q4}/{a.scene}/clip.json')); lo = np.array(cj['lo'], np.float32); hi = np.array(cj['hi'], np.float32)
IDX = np.array([[c] + [3 + c * 15 + k for k in range(15)] for c in range(3)])        # stored field of (channel c, basis k)
dev = 'cuda'; tm = {}; torch.cuda.reset_peak_memory_stats(); T0 = time.time()
# exact gradient g at A* of 0.5 * sum_cams sum_pix (render - target)^2
t = time.time(); g = tr.model(A); [getattr(g, n).requires_grad_(True) for n in ('_xyz', '_scaling', '_rotation', '_opacity', '_features_dc', '_features_rest')]
for c, T in zip(cams, tr.T):
    (0.5 * ((tr.render(c, g, tr.s1.PIPE, tr.BG)['render'] - T.float()) ** 2).sum()).backward()
G = grad59(g)[:, 11:].detach().cpu().numpy(); del g; torch.cuda.empty_cache(); tm['gradient_s'] = time.time() - t
Gc = torch.tensor(G[:, IDX], device=dev)                                                 # (K,3,16)
# probes
xyz = torch.tensor(raw0[:, :3], device=dev); mdl = tr.model(A)
shs = mdl.get_features.detach().transpose(1, 2).reshape(K, 3, 16)
eye = torch.eye(16, device=dev)
def basis(d): return eval_sh(3, eye[None].expand(d.shape[0], 16, 16), d)                 # (n,16): Y_k(d)
edges = knn_undirected_edges(knn_indices(raw0[:, :3], a.kc)) if a.method == 'pair' else None
def probe_pass(seed, edge_t=None, pair_t=None):
    gen = torch.Generator(device=dev).manual_seed(seed); Om = np.zeros((nc, K), np.float32); M = np.zeros((nc, K, 3), bool)
    Se = torch.zeros(edge_t.shape[0], device=dev) if edge_t is not None else None; Op = np.zeros((nc, pair_t.shape[0]), np.float32) if pair_t is not None else None
    for ci, c in enumerate(cams):
        d = xyz - c.camera_center[None]; d = d / d.norm(dim=1, keepdim=True)
        raw_col = eval_sh(3, shs, d) + 0.5; M[ci] = (raw_col > 0).cpu().numpy()
        col = raw_col.clamp_min(0).detach().requires_grad_(True)
        im = tr.render(c, mdl, tr.s1.PIPE, tr.BG, override_color=col)['render']; U = []
        for p in range(a.P):
            z = torch.randint(0, 2, im.shape, generator=gen, device=dev).float() * 2 - 1
            U.append(torch.autograd.grad(im, col, grad_outputs=z, retain_graph=p < a.P - 1)[0])
        U = torch.cat(U, 1)                                                              # (K, 3P) probes of w_i
        Om[ci] = (U ** 2).mean(1).cpu().numpy()
        if Se is not None: Se += (U[edge_t[:, 0]] * U[edge_t[:, 1]]).mean(1)
        if Op is not None: Op[ci] = (U[pair_t[:, 0]] * U[pair_t[:, 1]]).mean(1).cpu().numpy()
    return Om, M, Se
t = time.time()
et = torch.tensor(edges, device=dev, dtype=torch.long) if edges is not None else None
Om1, M, Se = probe_pass(a.seed * 2 + 1, edge_t=et)
pairs = np.zeros((0, 2), np.int64)
if a.method == 'pair':
    S_ii = Om1.sum(0); sc = Se.cpu().numpy() / np.sqrt(np.maximum(S_ii[edges[:, 0]] * S_ii[edges[:, 1]], 1e-30))
    ok = sc > 0; pairs = greedy_pairs_from_edges(edges[ok].astype(np.int32), (-sc[ok]).astype(np.float32), K, None).astype(np.int64)
pt = torch.tensor(pairs, device=dev) if a.method == 'pair' else None
gen2 = a.seed * 2 + 2
Om2, _, _ = probe_pass(gen2) if a.method == 'single' else (None, None, None)
if a.method == 'pair':                                                                   # pass 2 also yields Om_ii (same probes as single's pass 2)
    def pass2():
        global Op
        gen = torch.Generator(device=dev).manual_seed(gen2); Om = np.zeros((nc, K), np.float32); Op = np.zeros((nc, len(pairs)), np.float32)
        for ci, c in enumerate(cams):
            d = xyz - c.camera_center[None]; d = d / d.norm(dim=1, keepdim=True)
            col = (eval_sh(3, shs, d) + 0.5).clamp_min(0).detach().requires_grad_(True)
            im = tr.render(c, mdl, tr.s1.PIPE, tr.BG, override_color=col)['render']; U = []
            for p in range(a.P):
                z = torch.randint(0, 2, im.shape, generator=gen, device=dev).float() * 2 - 1
                U.append(torch.autograd.grad(im, col, grad_outputs=z, retain_graph=p < a.P - 1)[0])
            U = torch.cat(U, 1); Om[ci] = (U ** 2).mean(1).cpu().numpy(); Op[ci] = (U[pt[:, 0]] * U[pt[:, 1]]).mean(1).cpu().numpy()
        return Om
    Om2 = pass2()
Om = 0.5 * (Om1 + Om2); del Om1, Om2; tm['probes_s'] = time.time() - t
centers = torch.stack([c.camera_center for c in cams])                                    # (nc,3)
# candidates: floor / floor+1 (clipped); start = nearest
At = torch.tensor(A, device=dev); lo_t = torch.tensor(lo, device=dev); st = torch.tensor(np.where(hi > lo, hi - lo, 1.0) / L, device=dev, dtype=torch.float32)
fl = torch.floor((At - lo_t) / st).clamp(0, L); ce = (torch.floor((At - lo_t) / st) + 1).clamp(0, L)
cur = torch.tensor(nearest(A, lo, hi).astype(np.float32), device=dev)
def vals(code): return lo_t + code * st                                                    # (n,48) dequantized
def block(idx, ci_i, Omc, Mi, Mj=None, idx_j=None):
    """sum over cams of Om * m_i m_j * Y_i Y_j' -> (n,3,16,16)"""
    n = len(idx); Hs = torch.zeros(n, 3, 16, 16, device=dev)
    for k0 in range(0, nc, 16):
        ks = slice(k0, min(nc, k0 + 16))
        di = xyz[idx][:, None] - centers[None, ks]; di = di / di.norm(dim=2, keepdim=True); Yi = basis(di.reshape(-1, 3)).reshape(n, -1, 16)
        if idx_j is None: Yj = Yi
        else: dj = xyz[idx_j][:, None] - centers[None, ks]; dj = dj / dj.norm(dim=2, keepdim=True); Yj = basis(dj.reshape(-1, 3)).reshape(n, -1, 16)
        w = torch.tensor(Omc[ks].T, device=dev)[:, :, None] * torch.tensor(Mi[ks].transpose(1, 0, 2), device=dev).float()
        if Mj is not None: w = w * torch.tensor(Mj[ks].transpose(1, 0, 2), device=dev).float()
        Hs += torch.einsum('nkc,nka,nkb->ncab', w, Yi, Yj)
    return Hs
def solve_single(idx):
    idx_t = torch.tensor(idx, device=dev); Hb = block(idx_t, None, Om[:, idx], M[:, idx])
    It = torch.tensor(IDX, device=dev)
    code = cur[idx_t][:, It]; f = fl[idx_t][:, It]; e = ce[idx_t][:, It]; a_ = At[idx_t][:, It]
    lo_c, st_c = lo_t[It], st[It]; d = lo_c + code * st_c - a_; gg = Gc[idx_t]; q0 = None
    for s in range(a.S):
        for k in range(16):
            alt = torch.where(code[..., k] == f[..., k], e[..., k], f[..., k]); D = (alt - code[..., k]) * st_c[:, k]
            gk = gg[..., k] + (Hb[..., k, :] * d).sum(-1); dq = 2 * gk * D + Hb[..., k, k] * D * D
            flip = (dq < 0) & (alt != code[..., k]); code[..., k] = torch.where(flip, alt, code[..., k]); d[..., k] += torch.where(flip, D, torch.zeros_like(D))
    new = cur[idx_t].clone(); new[:, It.reshape(-1)] = code.reshape(len(idx), -1); cur[idx_t] = new
    return int(len(idx) * 3 * 16 * a.S)
def solve_pair(pr):
    i = torch.tensor(pr[:, 0], device=dev); j = torch.tensor(pr[:, 1], device=dev); sel = np.searchsorted(pair_index, pr[:, 0])
    Hii = block(i, None, Om[:, pr[:, 0]], M[:, pr[:, 0]]); Hjj = block(j, None, Om[:, pr[:, 1]], M[:, pr[:, 1]])
    Hij = block(i, None, Op[:, sel], M[:, pr[:, 0]], M[:, pr[:, 1]], idx_j=j)
    It = torch.tensor(IDX, device=dev); lo_c, st_c = lo_t[It], st[It]
    C = [cur[x][:, It] for x in (i, j)]; F = [fl[x][:, It] for x in (i, j)]; E = [ce[x][:, It] for x in (i, j)]
    Dd = [lo_c + C[z] * st_c - At[x][:, It] for z, x in enumerate((i, j))]; Gg = [Gc[i], Gc[j]]
    for s in range(a.S):
        for z in (0, 1):
            Hs, Hx = (Hii, Hij) if z == 0 else (Hjj, Hij.transpose(-1, -2))
            for k in range(16):
                code = C[z]; alt = torch.where(code[..., k] == F[z][..., k], E[z][..., k], F[z][..., k]); D = (alt - code[..., k]) * st_c[:, k]
                gk = Gg[z][..., k] + (Hs[..., k, :] * Dd[z]).sum(-1) + (Hx[..., k, :] * Dd[1 - z]).sum(-1)
                dq = 2 * gk * D + Hs[..., k, k] * D * D; flip = (dq < 0) & (alt != code[..., k])
                code[..., k] = torch.where(flip, alt, code[..., k]); Dd[z][..., k] += torch.where(flip, D, torch.zeros_like(D))
    for z, x in enumerate((i, j)):
        new = cur[x].clone(); new[:, It.reshape(-1)] = C[z].reshape(len(x), -1); cur[x] = new
    return int(len(pr) * 2 * 3 * 16 * a.S)
t = time.time(); updates = 0; CH = 4096
if a.method == 'pair':
    order = np.argsort(pairs[:, 0]); pairs = pairs[order]; pair_index = pairs[:, 0]; Op = Op[:, order]
    for s0 in range(0, len(pairs), CH // 2): updates += solve_pair(pairs[s0:s0 + CH // 2])
    rest = np.setdiff1d(np.arange(K), pairs.reshape(-1))
else: rest = np.arange(K)
for s0 in range(0, len(rest), CH): updates += solve_single(rest[s0:s0 + CH])
tm['solve_s'] = time.time() - t; torch.cuda.synchronize()
codes = cur.cpu().numpy().astype(np.uint16); np.save(f'{out}/codes.npy', codes)
qn = nearest(A, lo, hi); enc_s = time.time() - T0
res = dict(scene=a.scene, method=a.method, config=vars(a), K=K, n_pairs=int(len(pairs)), frac_paired=2 * len(pairs) / K, coord_updates=updates,
           frac_codes_changed_vs_nearest=float((codes != qn).mean()), encoder_s=enc_s, **tm, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
del mdl; torch.cuda.empty_cache()
res['data_nearest'] = cj['data_clipped']; res['data_method'] = tr.data_term(deq(codes, lo, hi))
json.dump(res, open(f'{out}/round.json', 'w'), indent=1); print(json.dumps(res, indent=1))
