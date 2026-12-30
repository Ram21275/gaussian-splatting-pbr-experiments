"""Re-encode official NanoGS at exact counts and closest matched file bytes."""
import argparse
import json
import math
import resource
import time
from pathlib import Path

from nanogs.simplification import simplify
from nanogs.utils.params import CostParams, RunParams
from plyfile import PlyData

from rollout import HERE, OUT, sha
import sys
sys.path.insert(0, str(HERE.parent / "s7"))
import mlib as L


def ply_count(path):
    return len(PlyData.read(path)["vertex"])


def run(scene, fraction, kind):
    base = OUT / scene / f"K_{fraction:g}"
    prior = Path(L.S1) / "runs" / scene / f"A_{fraction:g}" / "point_cloud.ply"
    dense = Path(L.dense_ply(scene))
    n = ply_count(dense)
    exact = int(round(fraction * n))
    if kind == "exact":
        target = exact
        reference_bytes = None
        label = "A_exact"
    else:
        b = json.loads((base / "B" / "encode.json").read_text())
        reference_bytes = b["total_bytes"]
        vertex = PlyData.read(prior)["vertex"]
        row_bytes = vertex.data.dtype.itemsize
        header_bytes = prior.stat().st_size - len(vertex) * row_bytes
        target = int(round((reference_bytes - header_bytes) / row_bytes))
        label = "A_bytes"
    out = base / label
    if out.exists():
        raise FileExistsError(f"Preserving existing experiment: {out}")
    out.mkdir(parents=True)
    path = out / "point_cloud.ply"
    ratio = (target - 0.5) / n
    assert math.ceil(n * ratio) == target
    rp = RunParams(ratio=ratio, merge_cap=.5, k=16, opacity_threshold=.1)
    cp = CostParams(lam_geo=1., lam_sh=1.)
    start = time.monotonic()
    simplify(str(dense), str(path), rp, cp)
    elapsed = time.monotonic() - start
    count = ply_count(path)
    assert count == target
    if kind == "exact":
        assert sha(path) == sha(prior), "Official exact-count rerun differs from Stage 1"
    result = dict(scene=scene, arm=label, fraction=fraction, count=count,
                  target_count=target, ratio=ratio, ply_bytes=path.stat().st_size,
                  sidecar_bytes=0, total_bytes=path.stat().st_size,
                  reference_bytes=reference_bytes,
                  byte_delta=(path.stat().st_size - reference_bytes) if reference_bytes else None,
                  encode_seconds=elapsed,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                  ply_sha256=sha(path))
    (out / "encode.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("bicycle", "garden", "room"))
    parser.add_argument("fraction", type=float, choices=(.1, .25))
    parser.add_argument("kind", choices=("exact", "bytes"))
    args = parser.parse_args()
    run(args.scene, args.fraction, args.kind)
