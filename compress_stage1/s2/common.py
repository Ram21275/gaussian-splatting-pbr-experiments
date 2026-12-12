"""Shared Stage 2 code: PLY I/O in raw 3DGS parameter space, residual encoding, token features, network, samplers.
Parameter vector per splat (59): xyz(3) | log-scale(3) | raw quaternion wxyz(4) | opacity logit(1) | f_dc(3) + f_rest(45) as stored in the PLY.
"""
import os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from plyfile import PlyData, PlyElement

S1 = '/media/kavinder/hdd3/RAM/compress_stage1'
R2 = os.environ.get('S2_ROOT', f'{S1}/runs2')   # output root; the smoke test uses runs2/smoke
FIELDS = (['x', 'y', 'z'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)] + ['opacity']
          + [f'f_dc_{i}' for i in range(3)] + [f'f_rest_{i}' for i in range(45)])
D = len(FIELDS)            # 59
K_DENSE, K_MERGED = 16, 8  # context tokens per splat
TOK = 3 + 3 + 4 + 1 + 48 + 1   # token feature size (60)
OWN = 3 + 4 + 1 + 48 + 1       # own feature size (57)
OP_CLAMP = 12.0

def read_params(path):
    v = PlyData.read(path)['vertex'].data
    return np.stack([np.asarray(v[f], dtype=np.float32) for f in FIELDS], 1)

def write_like(template, out, P):
    """copy every property of the template PLY, overwrite the 59 parameter columns with P (same row order), write binary"""
    src = PlyData.read(template)['vertex'].data; assert len(src) == len(P), (len(src), len(P))
    arr = src.copy()
    for i, f in enumerate(FIELDS): arr[f] = P[:, i].astype(arr.dtype[f])
    os.makedirs(os.path.dirname(out), exist_ok=True); tmp = out + '.tmp'
    PlyData([PlyElement.describe(arr, 'vertex')]).write(tmp); os.replace(tmp, out)

def quat_to_rot(q):
    """q (...,4) wxyz, not necessarily unit -> rotation matrix (...,3,3)"""
    q = F.normalize(q, dim=-1); w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))

def frame(PA):
    """local frame of each merged splat: rotation R (n,3,3) and mean scale s (n,1)"""
    return quat_to_rot(PA[:, 6:10]), PA[:, 3:6].mean(1, keepdim=True).exp()

def encode_residual(PA, PB):
    """raw residual B-A with the position part rotated into A's local frame and divided by A's mean scale"""
    R, s = frame(PA); d = PB - PA
    dx = torch.einsum('nji,nj->ni', R, d[:, :3]) / s           # R^T (xB - xA) / s
    return torch.cat([dx, d[:, 3:]], 1)

def decode_residual(PA, r):
    R, s = frame(PA)
    dx = torch.einsum('nij,nj->ni', R, r[:, :3] * s)
    return PA + torch.cat([dx, r[:, 3:]], 1)

def canon_q(q):
    q = F.normalize(q, dim=-1); return torch.where(q[:, :1] < 0, -q, q)

def own_feats(PA, med_logscale):
    """57 features of the merged splat itself (scene-relative log-scale, unit quaternion, opacity, SH, log mean scale)"""
    ls = PA[:, 3:6] - med_logscale
    return torch.cat([ls, canon_q(PA[:, 6:10]), PA[:, 10:11].clamp(-OP_CLAMP, OP_CLAMP), PA[:, 11:], ls.mean(1, keepdim=True)], 1)

def tokens(PA, idx, src, is_dense):
    """context tokens for merged splats PA (n,59) from neighbours src[idx] (n,k,59) -> (n,k,60)"""
    R, s = frame(PA); Q = src[idx]                                            # (n,k,59)
    rel = torch.einsum('nji,nkj->nki', R, Q[..., :3] - PA[:, None, :3]) / s[:, None]
    rel = rel.clamp(-50, 50)
    dls = Q[..., 3:6] - PA[:, None, 3:6]
    q = F.normalize(Q[..., 6:10], dim=-1); q = torch.where(q[..., :1] < 0, -q, q)
    op = Q[..., 10:11].clamp(-OP_CLAMP, OP_CLAMP)
    dsh = Q[..., 11:] - PA[:, None, 11:]
    flag = torch.full_like(op, 1.0 if is_dense else -1.0)
    return torch.cat([rel, dls, q, op, dsh, flag], -1)

class Net(nn.Module):
    """context encoder (run once per splat) + trunk (run once per step / NFE)"""
    def __init__(self, width=256, tok=128, blocks=3):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(TOK, tok), nn.SiLU(), nn.Linear(tok, tok))
        self.qry = nn.Sequential(nn.Linear(OWN, tok), nn.SiLU(), nn.Linear(tok, tok))
        self.heads = 4
        self.inp = nn.Linear(OWN + tok + D + 16, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)
    def encode(self, own, tok):
        k = self.tok(tok); q = self.qry(own); n, m, c = k.shape; h = self.heads
        kh = k.view(n, m, h, c // h); qh = q.view(n, h, c // h)
        a = torch.softmax(torch.einsum('nmhc,nhc->nmh', kh, qh) / (c // h) ** 0.5, dim=1)
        return torch.einsum('nmh,nmhc->nhc', a, kh).reshape(n, c)
    def step(self, own, ctx, state, t):
        f = torch.arange(8, device=own.device, dtype=own.dtype); tt = t[:, None] * (2 ** f)[None] * np.pi
        temb = torch.cat([tt.sin(), tt.cos()], 1)
        x = self.inp(torch.cat([own, ctx, state, temb], 1))
        for b in self.blocks: x = x + b(x)
        return self.out(x)

def run_method(net, method, T, own, ctx, z=None, target=None):
    """method in {one, iter, flow}. Training (target given): returns loss per sample (n,). Inference: returns z-scored residual (n,59).
    one: 1 NFE. iter: T NFE, unrolled, loss on every step. flow: training = one NFE at random t; inference = T Euler steps from z."""
    n = own.shape[0]; dev = own.device
    if method == 'one':
        p = net.step(own, ctx, torch.zeros(n, D, device=dev), torch.zeros(n, device=dev))
        return ((p - target) ** 2).mean(1) if target is not None else p
    if method == 'iter':
        s = torch.zeros(n, D, device=dev); L = 0
        for k in range(T):
            s = s + net.step(own, ctx, s, torch.full((n,), k / T, device=dev))
            if target is not None: L = L + ((s - target) ** 2).mean(1)
        return L / T if target is not None else s
    if method == 'flow':
        if target is not None:
            t = torch.rand(n, device=dev); xt = (1 - t[:, None]) * z + t[:, None] * target
            return ((net.step(own, ctx, xt, t) - (target - z)) ** 2).mean(1)
        x = z
        for k in range(T): x = x + net.step(own, ctx, x, torch.full((n,), k / T, device=dev)) / T
        return x
    raise ValueError(method)

def load_cache(scene):
    """per-scene cache written by prep.py"""
    return torch.load(f'{R2}/cache/{scene}.pt', map_location='cpu', weights_only=False)

def dump(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p + '.tmp'; json.dump(d, open(tmp, 'w'), indent=1); os.replace(tmp, p)
