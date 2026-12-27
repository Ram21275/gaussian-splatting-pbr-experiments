"""check.py : before the rollout (room 10% PLY): writer and reload mapping vs the official I/O; GPU G vs S10's overlap;
split accumulation on a small subset."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from decode import *
from invsplit import whitened, overlap
D = f'{L.S1}/backward'; os.makedirs(f'{D}/check', exist_ok=True)
hdr, mu, op, sc, q, sh, app = L.read_ply(L.official_ply('room')); S = dict(mu=mu, sc=sc, q=q, op=op, sh=sh); B = bank()
ids = np.sort(np.random.default_rng(0).choice(len(mu), 3000, replace=False)); out = {}
A, Bm, _ = split(take(S, ids), B[np.random.default_rng(1).integers(0, 16, len(ids))]); C = cat(A, Bm)
L.store_ply(f'{D}/check/official.ply', hdr, C['mu'], np.clip(C['op'], 0, 1).astype(np.float32), C['sc'], C['q'], C['sh'], app)
write_ply(f'{D}/check/fast.ply', hdr, app, C); out['writer_bytes_identical'] = L.sha(f'{D}/check/official.ply') == L.sha(f'{D}/check/fast.ply')
_, m2, o2, s2, q2, h2, _ = L.read_ply(f'{D}/check/official.ply'); R = as_reloaded(C)
out['reload_mapping_max_diff'] = float(max(np.abs(a - b).max() for a, b in zip((R['mu'], R['op'], R['sc'], R['q'], R['sh']), (m2, o2, s2, q2, h2))))
pick, info = choose_real(S, ids, B); nb = neighbours(S['mu'], ids); N = {k: S[k][nb] for k in KEYS}
z, Cn = whitened(take(S, ids), N['mu'], N['sc'], N['q']); G = overlap(z, Cn, B)[0]; ref = G.argmax(1)
chosen_gap = G.max(1) - G[np.arange(len(ids)), pick]
out['G_argmax_agreement'] = float((pick == ref).mean()); out['G_max_score_gap_of_disagreements'] = float(chosen_gap.max()); out.update(info)
print(json.dumps(out)); json.dump(out, open(f'{D}/check/check.json', 'w'), indent=1)
