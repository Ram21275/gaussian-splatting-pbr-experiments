"""probe.py: training-free local probe images and the two image-based scores (B: existing detail, C: merge damage).
Uses only splat parameters (no cameras, no photos). See protocol.md for the frozen settings.

For each fixed direction v in {+x,-x,+y,-y,+z,-z} (world axes) an orthographic G x G grid is placed in the plane orthogonal to v,
ONCE per pair and direction: it is the square that covers the union of the projected 3-sigma footprints of i, j and m_e, enlarged by
the fixed margin, and both the before image (i and j, composited in depth order) and the after image (m_e alone) are sampled on it.
Per splat and pixel: alpha = min(0.99, o * exp(-q/2)) and alpha < 1/255 -> 0, with q the projected Mahalanobis distance using the
projected covariance plus a 0.3 px^2 low-pass (3DGS conventions); colour c = max(SH_deg3(v) + 0.5, 0) with the 3DGS eval_sh basis.
Front-to-back over transparent: a = sum_k T_k alpha_k, C = sum_k T_k alpha_k c_k (opacity applied exactly once).
Grid extent is relative to the local footprint, so both scores measure damage relative to the pair's own footprint
(scale-free), not in physical units."""
import math, numpy as np, torch
GRID, MARGIN, NSIG = 16, 0.10, 3.0
C0, C1 = 0.28209479177387814, 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
DIRS = [((1, 0, 0), 1, 2), ((-1, 0, 0), 1, 2), ((0, 1, 0), 2, 0), ((0, -1, 0), 2, 0), ((0, 0, 1), 0, 1), ((0, 0, -1), 0, 1)]

def sh_basis(d):
    x, y, z = map(float, d); xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return [C0, -C1 * y, C1 * z, -C1 * x, C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
            C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy), C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]

def sh_color(sh48, d):
    """sh48 (n,48) in PLY order: f_dc_0..2, then f_rest channel-major (3 x 15) -> (n,3) colour, clamped at 0 like the renderer"""
    n = sh48.shape[0]; s = torch.empty(n, 3, 16, dtype=sh48.dtype, device=sh48.device)
    s[:, :, 0] = sh48[:, :3]; s[:, :, 1:] = sh48[:, 3:].reshape(n, 3, 15)
    return (s @ torch.tensor(sh_basis(d), dtype=sh48.dtype, device=sh48.device) + 0.5).clamp_min(0)

def quat_R(q):
    q = q / q.norm(dim=1, keepdim=True); w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)

def proj(P, a, b):
    """projected 2D means and covariances of splat set P (dict of tensors) onto plane axes (a, b)"""
    R = quat_R(P['q']); Sig = R @ torch.diag_embed(P['sc'] * P['sc']) @ R.transpose(1, 2)
    return P['mu'][:, [a, b]], Sig[:, [a, b]][:, :, [a, b]]

def grid_for(Pb, Pa, a, b, G):
    """square grid covering the union of the 3-sigma footprints of the before and after splats, plus MARGIN; -> (centre, half-width)"""
    lo, hi = [], []
    for P in (Pb, Pa):
        m2, S2 = proj(P, a, b); e = NSIG * torch.sqrt(torch.stack([S2[:, 0, 0], S2[:, 1, 1]], 1))
        lo.append(m2 - e); hi.append(m2 + e)
    lo = torch.cat(lo).min(0).values; hi = torch.cat(hi).max(0).values
    return (lo + hi) / 2, float((hi - lo).max()) / 2 * (1 + MARGIN)

def image(P, d, a, b, c, h, G):
    """accumulated alpha (G,G) and premultiplied colour (G,G,3) of splat set P on the grid (centre c, half-width h)"""
    px = 2 * h / G; u = (torch.arange(G, dtype=P['mu'].dtype, device=P['mu'].device) + 0.5) * px - h
    U, V = torch.meshgrid(u, u, indexing='ij')
    z = P['mu'] @ torch.tensor(d, dtype=P['mu'].dtype, device=P['mu'].device); o = torch.argsort(z, stable=True)   # front first
    m2, S2 = proj({k: P[k][o] for k in ('mu', 'sc', 'q')}, a, b); m2 = m2 - c
    S2 = S2 + 0.3 * px * px * torch.eye(2, dtype=S2.dtype, device=S2.device)
    det = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] ** 2; ia, ib, ic = S2[:, 1, 1] / det, -S2[:, 0, 1] / det, S2[:, 0, 0] / det
    dx = U[None] - m2[:, 0, None, None]; dy = V[None] - m2[:, 1, None, None]
    g = torch.exp(-0.5 * (ia[:, None, None] * dx * dx + 2 * ib[:, None, None] * dx * dy + ic[:, None, None] * dy * dy))
    al = torch.clamp(P['op'][o][:, None, None] * g, max=0.99); al = torch.where(al < 1 / 255, torch.zeros_like(al), al)
    T = torch.cumprod(torch.cat([torch.ones_like(al[:1]), 1 - al[:-1]]), 0); w = T * al
    return w.sum(0), torch.einsum('nuv,nc->uvc', w, sh_color(P['sh'][o], d))

def grad(x):
    """the one finite-difference operator for every arm: forward differences along both grid axes, flattened together"""
    return torch.cat([(x[1:] - x[:-1]).reshape(-1), (x[:, 1:] - x[:, :-1]).reshape(-1)])

def terms(Pb, Pa, G=GRID, same=False):
    """raw per-pair terms averaged over the six directions:
    cA = MAE(a-, a+), cC = MAE(grad C-, grad C+)  (C arm);  bA = mean|grad a-|, bC = mean|grad C-|  (B arm).
    same=True: the after image is the before image itself (identity check)."""
    out = np.zeros(4)
    for d, a, b in DIRS:
        c, h = grid_for(Pb, Pa, a, b, G)
        ab, Cb = image(Pb, d, a, b, c, h, G)
        aa, Ca = (ab, Cb) if same else image(Pa, d, a, b, c, h, G)
        out += [float((ab - aa).abs().mean()), float((grad(Cb) - grad(Ca)).abs().mean()),
                float(grad(ab).abs().mean()), float(grad(Cb).abs().mean())]
    return out / len(DIRS)

LAMBDA = 1.0
def C_score(t, n): return t[..., 0] / n[0] + LAMBDA * t[..., 1] / n[1]
def B_score(t, n): return t[..., 2] / n[2] + LAMBDA * t[..., 3] / n[3]

def tens(D, idx, dev='cuda'):
    """splat subset as float64 tensors from a dict of numpy arrays"""
    return {k: torch.as_tensor(np.asarray(D[k])[idx].astype(np.float64).reshape(len(idx), -1) if k != 'op' else
                               np.asarray(D[k])[idx].astype(np.float64), device=dev) for k in ('mu', 'sc', 'q', 'op', 'sh')}
