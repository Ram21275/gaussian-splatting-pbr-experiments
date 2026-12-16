"""bprobe.py: batched implementation of the frozen probe terms (probe.terms) for many pairs at once (GPU, float64).
Same directions, grid rule (union of 3-sigma footprints of i, j, m_e + 10% margin, placed once per pair and direction), 3DGS alpha
conventions, SH colour, two-layer compositing (front = smaller v.mu, equal depth -> i first, as the stable sort in probe.image),
forward-difference gradient and term definitions. Returns (B, 4): cA, cC, bA, bC averaged over the six directions."""
import numpy as np, torch
import probe as PB
from mlib import moment_matching

def _proj(mu, sc, q, a, b):
    R = PB.quat_R(q); Sig = R @ torch.diag_embed(sc * sc) @ R.transpose(1, 2)
    return mu[:, [a, b]], Sig[:, [a, b]][:, :, [a, b]]

def _alpha(m2, S2, c, U, V, px, op):
    S2 = S2 + 0.3 * (px * px)[:, None, None] * torch.eye(2, dtype=S2.dtype, device=S2.device)
    det = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] ** 2; ia, ib, ic = S2[:, 1, 1] / det, -S2[:, 0, 1] / det, S2[:, 0, 0] / det
    m = m2 - c; dx = U - m[:, 0, None, None]; dy = V - m[:, 1, None, None]
    g = torch.exp(-0.5 * (ia[:, None, None] * dx * dx + 2 * ib[:, None, None] * dx * dy + ic[:, None, None] * dy * dy))
    al = torch.clamp(op[:, None, None] * g, max=0.99); return torch.where(al < 1 / 255, torch.zeros_like(al), al)

def _gmean(x):
    """mean |forward differences| along both grid axes per batch item (x: (B,G,G) or (B,G,G,3)), same as probe.grad + mean"""
    d1 = (x[:, 1:] - x[:, :-1]).abs(); d2 = (x[:, :, 1:] - x[:, :, :-1]).abs()
    n = d1[0].numel() + d2[0].numel(); return (d1.reshape(len(x), -1).sum(1) + d2.reshape(len(x), -1).sum(1)) / n

def terms_batch(Pi, Pj, Pm, G=PB.GRID):
    """Pi, Pj, Pm: dicts of float64 tensors mu (B,3), sc (B,3), q (B,4), op (B,), sh (B,48)"""
    B = Pi['mu'].shape[0]; out = torch.zeros(B, 4, dtype=torch.float64, device=Pi['mu'].device)
    k = torch.arange(G, dtype=torch.float64, device=Pi['mu'].device) + 0.5
    for d, a, b in PB.DIRS:
        pr = [_proj(P['mu'], P['sc'], P['q'], a, b) for P in (Pi, Pj, Pm)]
        lo = torch.stack([m2 - PB.NSIG * torch.sqrt(torch.stack([S2[:, 0, 0], S2[:, 1, 1]], 1)) for m2, S2 in pr]).min(0).values
        hi = torch.stack([m2 + PB.NSIG * torch.sqrt(torch.stack([S2[:, 0, 0], S2[:, 1, 1]], 1)) for m2, S2 in pr]).max(0).values
        c = (lo + hi) / 2; h = (hi - lo).max(1).values / 2 * (1 + PB.MARGIN); px = 2 * h / G
        u = k[None] * px[:, None] - h[:, None]; U = u[:, :, None].expand(B, G, G); V = u[:, None, :].expand(B, G, G)
        al = [_alpha(m2, S2, c, U, V, px, P['op']) for (m2, S2), P in zip(pr, (Pi, Pj, Pm))]
        col = [PB.sh_color(P['sh'], d) for P in (Pi, Pj, Pm)]
        dv = torch.tensor(d, dtype=torch.float64, device=Pi['mu'].device)
        i_front = (Pi['mu'] @ dv <= Pj['mu'] @ dv)[:, None, None]
        af = torch.where(i_front, al[0], al[1]); ab = torch.where(i_front, al[1], al[0])
        cf = torch.where(i_front[..., None], col[0][:, None, None], col[1][:, None, None])
        cb = torch.where(i_front[..., None], col[1][:, None, None], col[0][:, None, None])
        wf = af; wb = (1 - af) * ab
        a_b = wf + wb; C_b = wf[..., None] * cf + wb[..., None] * cb
        a_a = al[2]; C_a = a_a[..., None] * col[2][:, None, None]
        out[:, 0] += (a_b - a_a).abs().reshape(B, -1).mean(1); out[:, 1] += _gmean(C_b - C_a)
        out[:, 2] += _gmean(a_b); out[:, 3] += _gmean(C_b)
    return out / len(PB.DIRS)

def score_edges(A, E, chunk=40000, dev='cuda'):
    """terms for edges E (n,2) of the state A (dict of numpy arrays mu, sc, q, op, sh): m_e by the official moment_matching"""
    out = np.empty((len(E), 4)); keys = ('mu', 'sc', 'q', 'op', 'sh')
    for s in range(0, len(E), chunk):
        e = E[s:s + chunk]; i, j = e[:, 0], e[:, 1]
        m = moment_matching(*[A[k][i] for k in keys], *[A[k][j] for k in keys])
        T = lambda arrs: {k: torch.as_tensor(np.asarray(x, np.float64), device=dev) for k, x in zip(keys, arrs)}
        Pi = T([A[k][i] for k in keys]); Pj = T([A[k][j] for k in keys]); Pm = T(m)
        out[s:s + chunk] = terms_batch(Pi, Pj, Pm).cpu().numpy()
    return out
