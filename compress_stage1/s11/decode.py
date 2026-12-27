"""decode.py <coarse.ply> <K_target> <longest|cost|real> <out.ply> : backward-NanoGS rollout (protocol.md).
Reads only the coarse PLY. Every split replaces its parent; batch 2 splits the children of batch 1."""
import os, sys, json, math, time, resource, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{H}/../s10')
from invsplit import L, KEYS, SEED, R_SPLIT, bank, frame, split, official_cost, take, cat
from nanogs.utils.splat_utils import logit, sigmoid, quat_normalize
from scipy.spatial import cKDTree
CHUNK_COST, CHUNK_G, KNN = 25_000, 8_000, 16

def as_reloaded(S):
    """activated values as they come back from the official store_ply -> read_ply"""
    f = lambda a: a.astype(np.float32)
    op = sigmoid(f(logit(np.clip(S['op'], 0, 1).astype(np.float32))))
    sc = np.exp(np.clip(f(np.log(np.maximum(S['sc'], 1e-12))), -30.0, 30.0))
    return dict(mu=f(S['mu']), sc=f(sc), q=f(quat_normalize(f(S['q']))), op=f(op), sh=f(S['sh']))

def write_ply(path, hdr, app, S):
    """same bytes as the official store_ply, without its per-row loop"""
    cols = dict(x=S['mu'][:, 0], y=S['mu'][:, 1], z=S['mu'][:, 2], opacity=logit(np.clip(S['op'], 0, 1).astype(np.float32)).astype(np.float32))
    sc = np.log(np.maximum(S['sc'], 1e-12)).astype(np.float32)
    for k in range(3): cols[f'scale_{k}'] = sc[:, k]
    for k in range(4): cols[f'rot_{k}'] = S['q'][:, k]
    for k, n in enumerate(app): cols[n] = S['sh'][:, k]
    assert all(t in ('float', 'float32') for t, _ in hdr.properties)
    out = np.zeros(len(S['mu']), dtype=[(n, '<f4') for _, n in hdr.properties])
    for _, n in hdr.properties:
        if n in cols: out[n] = cols[n]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        head = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(out)}'] + [f'property {t} {n}' for t, n in hdr.properties] + ['end_header']
        f.write(('\n'.join(head) + '\n').encode('ascii')); out.tofile(f)

def neighbours(mu, ids, k=KNN):
    _, nb = cKDTree(mu).query(mu[ids], k=k + 1, workers=-1)
    other = nb != ids[:, None]; other[other.all(1), -1] = False          # self absent (coincident centres): drop the last
    return nb[other].reshape(len(ids), k)

def chol_logn(x, S):
    """log N(x; 0, S) for batched 3x3 S, closed-form Cholesky"""
    a, b, c, d, e, f = S[..., 0, 0], S[..., 1, 0], S[..., 2, 0], S[..., 1, 1], S[..., 2, 1], S[..., 2, 2]
    l11 = a.clamp_min(1e-300).sqrt(); l21 = b / l11; l31 = c / l11
    l22 = (d - l21 * l21).clamp_min(1e-12).sqrt(); l32 = (e - l31 * l21) / l22; l33 = (f - l31 * l31 - l32 * l32).clamp_min(1e-12).sqrt()
    y1 = x[..., 0] / l11; y2 = (x[..., 1] - l21 * y1) / l22; y3 = (x[..., 2] - l31 * y1 - l32 * y2) / l33
    return -0.5 * (y1 * y1 + y2 * y2 + y3 * y3) - (l11.log() + l22.log() + l33.log()) - 1.5 * math.log(2 * math.pi)

def rot_scale(s):
    """principal frame and descending scales, float64 torch copy of invsplit.frame's output"""
    R, sc = frame(s['sc'], s['q']); return torch.as_tensor(R, device='cuda'), torch.as_tensor(sc, device='cuda')

@torch.no_grad()
def choose_real(S, ids, B):
    nb = neighbours(S['mu'], ids); out = np.zeros(len(ids), np.int64); V = torch.as_tensor(B, device='cuda')
    mu_all = torch.as_tensor(S['mu'], device='cuda').double(); sc_all = torch.as_tensor(S['sc'], device='cuda').double()
    q_all = torch.as_tensor(S['q'], device='cuda').double(); I = torch.eye(3, device='cuda', dtype=torch.float64)
    inner = I - R_SPLIT ** 2 * V[:, :, None] * V[:, None, :]; bad = 0
    def cov(i):
        q = q_all[i] / q_all[i].norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
        R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                         2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))
        return (R * sc_all[i].unsqueeze(-2) ** 2) @ R.transpose(-1, -2)
    for a in range(0, len(ids), CHUNK_G):
        part = ids[a:a + CHUNK_G]; j = torch.as_tensor(nb[a:a + CHUNK_G], device='cuda'); i = torch.as_tensor(part, device='cuda')
        R, s = rot_scale(take(S, part)); W = R.transpose(1, 2) / s[:, :, None]
        z = torch.einsum('nij,nkj->nki', W, mu_all[j] - mu_all[i][:, None]); C = W[:, None] @ cov(j) @ W[:, None].transpose(-1, -2)
        G = torch.empty((len(part), 16), dtype=torch.float64, device='cuda')
        for c in range(16):                                   # the parent term is common to all candidates and does not affect argmax
            Sig = C + inner[c]; m = R_SPLIT * V[c]
            G[:, c] = (torch.logsumexp(torch.stack([chol_logn(z - m, Sig), chol_logn(z + m, Sig)]), 0)).mean(1)
        finite = torch.isfinite(G); bad += int((~finite).sum()); out[a:a + len(part)] = torch.where(finite, G, -torch.inf).argmax(1).cpu().numpy()
    return out, dict(non_finite_G=bad)

def choose_cost(S, ids, B):
    out = np.zeros(len(ids), np.int64)
    for a in range(0, len(ids), CHUNK_COST):
        part = ids[a:a + CHUNK_COST]; rep = {k: np.repeat(S[k][part], 16, axis=0) for k in KEYS}
        A, Bm, _ = split(rep, np.tile(B, (len(part), 1)))
        out[a:a + len(part)] = official_cost(as_reloaded(A), as_reloaded(Bm)).reshape(-1, 16).argmin(1)
    return out, {}

def split_batch(S, ids, B, selector):
    """choose an axis for every parent in ids (all against the same scene), then split them all"""
    info = {}
    if selector == 'longest': pick = np.zeros(len(ids), np.int64)
    elif selector == 'real': pick, info = choose_real(S, ids, B)
    else: pick, info = choose_cost(S, ids, B)
    kids = []
    for a in range(0, len(ids), 200_000):
        A, Bm, inf = split(take(S, ids[a:a + 200_000]), B[pick[a:a + 200_000]]); kids.append((as_reloaded(A), as_reloaded(Bm), inf['min_eig'].min()))
    A, Bm = cat(*[k[0] for k in kids]), cat(*[k[1] for k in kids])
    info.update(min_child_eig=float(min(k[2] for k in kids)), axis_histogram=np.bincount(pick, minlength=16).tolist())
    return A, Bm, info

def schedule(K10, K25):
    assert 2 * K10 <= K25 <= 4 * K10, 'two batches cannot reach the target'
    q, odd = divmod(K25 - 2 * K10, 2); order = np.random.default_rng(SEED).permutation(K10)
    ids = np.concatenate([np.stack([2 * order[:q], 2 * order[:q] + 1], 1).ravel(), 2 * order[q:q + odd]])
    return np.sort(ids).astype(np.int64)

def interleave(A, B):
    out = {k: np.empty((2 * len(A['mu']),) + A[k].shape[1:], np.float32) for k in KEYS}
    for k in KEYS: out[k][0::2] = A[k]; out[k][1::2] = B[k]
    return out

def main(src, K25, selector, dst):
    torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); B = bank()
    hdr, mu, op, sc, q, sh, app = L.read_ply(src); S = dict(mu=mu, sc=sc, q=q, op=op, sh=sh); K10 = len(mu); log = dict(K10=K10, K_target=K25)
    A, Bm, log['batch1'] = split_batch(S, np.arange(K10), B, selector); S = interleave(A, Bm); log['after_batch1'] = len(S['mu']); assert log['after_batch1'] == 2 * K10
    ids = schedule(K10, K25); log['batch2_parents'] = len(ids)
    A, Bm, log['batch2'] = split_batch(S, ids, B, selector)
    keep = np.ones(len(S['mu']), bool); keep[ids] = False
    S = cat(take(S, keep), interleave(A, Bm)); log['after_batch2'] = len(S['mu']); assert log['after_batch2'] == K25
    assert all(np.isfinite(S[k]).all() for k in KEYS)
    write_ply(dst, hdr, app, S); log['decode_sec'] = time.time() - t0
    log.update(peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
               input_bytes=os.path.getsize(src), output_bytes=os.path.getsize(dst), selector=selector, load=os.getloadavg())
    log['reload_count'] = len(L.read_ply(dst)[1]); assert log['reload_count'] == K25; log['sha'] = L.sha(dst)
    json.dump(log, open(os.path.join(os.path.dirname(dst), 'decode.json'), 'w'), indent=1)
    print('RESULT', json.dumps({k: v for k, v in log.items() if not k.startswith('batch')}))

if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
