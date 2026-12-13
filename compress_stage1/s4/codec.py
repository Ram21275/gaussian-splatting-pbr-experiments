"""Container + per-channel min-max quantizer with real bit-packing (protocol section 3).
File: b'GSAP1\\n' | uint32 header_len | JSON header | geometry float32 (K,11) | appearance stream.
Appearance: bits == 32 -> float32 (K,48); else float32 min (48) | float32 max (48) | packed b-bit codes, row-major (K,48)."""
import json, struct, time, numpy as np
MAGIC = b'GSAP1\n'

def quantize(A, bits):
    """returns codes (uint16, K x 48), mn, mx (float32, 48); same rule for any coefficient set"""
    A = A.astype(np.float32); mn = A.min(0); mx = A.max(0); L = (1 << bits) - 1
    rng = np.where(mx > mn, mx - mn, 1.0).astype(np.float32)
    q = np.rint((A - mn) / rng * L).clip(0, L).astype(np.uint16)
    return q, mn.astype(np.float32), mx.astype(np.float32)

def dequantize(q, mn, mx, bits):
    L = (1 << bits) - 1; rng = np.where(mx > mn, mx - mn, 1.0).astype(np.float32)
    return (mn + q.astype(np.float32) * (rng / L)).astype(np.float32)

def pack(q, bits):
    v = q.reshape(-1).astype(np.uint32)
    planes = ((v[:, None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)       # (n, bits), LSB first
    return np.packbits(planes.reshape(-1), bitorder='little').tobytes()

def unpack(buf, n, bits):
    b = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder='little', count=n * bits).reshape(n, bits).astype(np.uint16)
    return (b << np.arange(bits, dtype=np.uint16)).sum(1, dtype=np.uint16)

def encode(path, raw, bits):
    """raw: (K,59) float32 stored values (FIELD_NAMES order). bits in {4,6,8,32}"""
    raw = np.ascontiguousarray(raw, np.float32); K = raw.shape[0]
    geo = raw[:, :11].tobytes(); A = raw[:, 11:]
    if bits == 32: app = A.tobytes()
    else:
        q, mn, mx = quantize(A, bits); app = mn.tobytes() + mx.tobytes() + pack(q, bits)
    hdr = json.dumps(dict(K=K, bits=bits, geo_bytes=len(geo), app_bytes=len(app), n_coef=48)).encode()
    with open(path, 'wb') as f: f.write(MAGIC + struct.pack('<I', len(hdr)) + hdr + geo + app)
    return dict(header_bytes=len(MAGIC) + 4 + len(hdr), geometry_bytes=len(geo), appearance_bytes=len(app),
                total_bytes=len(MAGIC) + 4 + len(hdr) + len(geo) + len(app))

def decode(path):
    """-> raw (K,59) float32, header dict"""
    with open(path, 'rb') as f: buf = f.read()
    assert buf[:len(MAGIC)] == MAGIC; o = len(MAGIC); (hl,) = struct.unpack('<I', buf[o:o + 4]); o += 4
    h = json.loads(buf[o:o + hl]); o += hl; K = h['K']; b = h['bits']
    geo = np.frombuffer(buf, np.float32, K * 11, o).reshape(K, 11); o += h['geo_bytes']
    if b == 32: A = np.frombuffer(buf, np.float32, K * 48, o).reshape(K, 48)
    else:
        mn = np.frombuffer(buf, np.float32, 48, o); mx = np.frombuffer(buf, np.float32, 48, o + 192)
        A = dequantize(unpack(buf[o + 384:o + h['app_bytes']], K * 48, b).reshape(K, 48), mn, mx, b)
    assert o + h['app_bytes'] == len(buf)
    return np.concatenate([geo, A], 1).astype(np.float32), h

def timed_decode(path, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); raw, h = decode(path); ts.append(time.perf_counter() - t)
    return raw, h, float(np.median(ts))
