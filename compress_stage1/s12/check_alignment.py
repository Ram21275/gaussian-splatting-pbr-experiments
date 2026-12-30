"""CPU-only independent replay of stored pairs and sidecar row alignment."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData

from rollout import OUT, L, sha
from stats import from_leaves, merge, local_gradient


def check(scene, fraction, arm):
    directory = OUT / scene / f"K_{fraction:g}" / arm
    meta = json.loads((directory / "encode.json").read_text())
    ply = directory / "point_cloud.ply"
    header, mu, op, sc, q, sh, names = L.read_ply(L.dense_ply(scene))
    threshold = min(.1, float(np.median(op)))
    keep = np.nonzero(op >= threshold)[0]
    stats = from_leaves(mu[keep], sc[keep], q[keep], op[keep], sh[keep])
    del header, mu, op, sc, q, sh, names, keep
    for index, entry in enumerate(meta["rounds"]):
        pairs = np.load(directory / f"round_{index}_pairs.npy", allow_pickle=False)
        assert pairs.shape == (entry["pairs"], 2)
        assert len(stats["weight"]) == entry["n_before"]
        stats = merge(stats, pairs)
        assert len(stats["weight"]) == entry["n_before"] - entry["pairs"]
    assert len(stats["weight"]) == meta["count"]
    # Compare against the exact float32 quaternion columns written to disk.
    # NanoGS read_ply normalizes them once more, introducing tiny roundoff.
    vertex = PlyData.read(ply)["vertex"].data
    q_raw = np.stack([vertex[f"rot_{axis}"] for axis in range(4)], axis=1)
    expected = local_gradient(stats, q_raw)
    with np.load(directory / "shading_v1.npz", allow_pickle=False) as data:
        assert int(data["version"][0]) == 1
        assert str(data["ply_sha256"]) == sha(ply) == meta["ply_sha256"]
        actual = data["gradient"]
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(delta.max())
    max_rel = float((delta / np.maximum(1e-6, np.abs(expected))).max())
    print(f"{scene} {fraction} {arm} gradient reload max_abs={max_abs:g} max_rel={max_rel:g}", flush=True)
    assert np.array_equal(actual, expected), "Gradient row alignment differs after export/reload"
    if arm == "B":
        official = Path(L.S1) / "runs" / scene / f"A_{fraction:g}" / "point_cloud.ply"
        assert sha(ply) == sha(official), "Official pair replay PLY mismatch"
    result = dict(scene=scene, fraction=fraction, arm=arm, count=len(actual),
                  rounds=len(meta["rounds"]), gradient_rows_aligned=True,
                  max_abs_reload_delta=max_abs, max_rel_reload_delta=max_rel,
                  ply_sha256=meta["ply_sha256"])
    (directory / "alignment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("bicycle", "garden", "room"))
    parser.add_argument("fraction", type=float, choices=(.1, .25))
    parser.add_argument("arm", choices=("B", "C"))
    args = parser.parse_args()
    check(args.scene, args.fraction, args.arm)
