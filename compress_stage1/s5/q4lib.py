"""4-bit follow-up helpers: grids (per-channel [lo, hi]), codes, codec-compatible writer (decoder = s4/codec.decode, unchanged)."""
import os, sys, json, struct, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 's4'), os.path.join(H, '..', 's3')]
from alib import S1, read_raw, set_model, s1_cpu_images
import codec
Q4 = f'{S1}/q4'; BITS = 4; L = (1 << BITS) - 1
BAND = np.array([0] * 3 + ([1] * 3 + [2] * 5 + [3] * 7) * 3)            # SH band of each of the 48 stored fields (dc0-2, rest c*15+k)
assert BAND.shape == (48,) and (BAND == 0).sum() == 3 and (BAND == 1).sum() == 9 and (BAND == 2).sum() == 15 and (BAND == 3).sum() == 21
CLIP_GRID = [0.0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]

def load(scene):
    raw0 = read_raw(f'{S1}/runs/{scene}/A_0.1/point_cloud.ply'); A = np.load(f'{S1}/appear/{scene}/fit/A_star.npy')
    rawS = raw0.copy(); rawS[:, 11:] = A; return raw0, rawS

def minmax_grid(A): return A.min(0).astype(np.float32), A.max(0).astype(np.float32)
def clip_grid(A, p_band):
    """per-channel quantile range; clip fraction p shared within an SH band (p_band: 4 values)"""
    p = np.array([p_band[b] for b in BAND]); lo = np.empty(48, np.float32); hi = np.empty(48, np.float32)
    for c in range(48):
        lo[c], hi[c] = (A[:, c].min(), A[:, c].max()) if p[c] == 0 else np.quantile(A[:, c], [p[c], 1 - p[c]])
    return lo, hi
def step(lo, hi): return np.where(hi > lo, hi - lo, 1.0).astype(np.float32) / L
def nearest(A, lo, hi): return np.rint((A - lo) / np.where(hi > lo, hi - lo, 1.0) * L).clip(0, L).astype(np.uint16)   # = codec.quantize rule
def floor_codes(A, lo, hi): return np.floor((A - lo) / np.where(hi > lo, hi - lo, 1.0) * L).clip(0, L).astype(np.int32)
def deq(q, lo, hi): return codec.dequantize(q, lo, hi, BITS)

def write(path, raw_geo, q, lo, hi):
    """same container, header and packing as codec.encode; decodes with codec.decode"""
    geo = np.ascontiguousarray(raw_geo[:, :11], np.float32).tobytes(); K = raw_geo.shape[0]
    app = lo.astype(np.float32).tobytes() + hi.astype(np.float32).tobytes() + codec.pack(q, BITS)
    hdr = json.dumps(dict(K=K, bits=BITS, geo_bytes=len(geo), app_bytes=len(app), n_coef=48)).encode()
    with open(path, 'wb') as f: f.write(codec.MAGIC + struct.pack('<I', len(hdr)) + hdr + geo + app)
    return dict(header_bytes=len(codec.MAGIC) + 4 + len(hdr), geometry_bytes=len(geo), appearance_bytes=len(app), total_bytes=os.path.getsize(path))

class Trainer:
    """training cameras + dense training renders; data term = mean over cameras of mean-pixel MSE (same as the pilot's fit/eval)"""
    def __init__(self, scene, raw0):
        import torch; self.torch = torch
        self.s1 = s1_cpu_images(); from gaussian_renderer import render; self.render = render
        self.args, _, sc = self.s1.load_scene(scene, ply=f'{S1}/runs/{scene}/A_0.1/point_cloud.ply')
        self.tr, self.te = sc.getTrainCameras(), sc.getTestCameras(); self.BG = self.s1.BG
        self.T = torch.load(f'{S1}/runs/{scene}/dense_train_renders.pt').cuda(); self.raw0 = raw0
    def model(self, A):
        raw = self.raw0.copy(); raw[:, 11:] = A
        return set_model(self.s1.GaussianModel(self.args.sh_degree), self.torch.tensor(raw, device='cuda'))
    def data_term(self, A):
        g = self.model(A)
        with self.torch.no_grad():
            v = float(np.mean([((self.render(c, g, self.s1.PIPE, self.BG)['render'] - t.float()) ** 2).mean().item() for c, t in zip(self.tr, self.T)]))
        del g; return v
