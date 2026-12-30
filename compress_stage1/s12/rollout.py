"""Official NanoGS replay (B) and shaded-cost selection (C), exact target K.

Run from the GAINS environment. Outputs live only under S12/image_results.
The B PLY must be byte-identical to the existing official A PLY.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "s7"))
import mlib as L
from nanogs.utils.params import CostParams
from stats import from_leaves, union, fit, merge, local_gradient

OUT = HERE / "image_results"
BLOCK = 100_000


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def adjusted_cost(edges, official, sh, stats):
    score = official.astype(np.float64).copy()
    for lo in range(0, len(edges), BLOCK):
        hi = min(lo + BLOCK, len(edges))
        i, j = edges[lo:hi, 0], edges[lo:hi, 1]
        parent = union(stats, i, j)
        shaded = fit(parent)["residual"]
        w, wi, wj = parent["weight"], stats["weight"][i], stats["weight"][j]
        flat_increment = w * parent["variance"] - wi * stats["variance"][i] - wj * stats["variance"][j]
        shaded_increment = w * shaded - wi * stats["residual"][i] - wj * stats["residual"][j]
        recovered = np.divide(flat_increment - shaded_increment, flat_increment,
                              out=np.zeros_like(flat_increment), where=flat_increment > 1e-20)
        recovered = np.clip(recovered, 0, 1)
        dc_diff = np.sum((sh[i, :3].astype(np.float64) - sh[j, :3].astype(np.float64)) ** 2, axis=1)
        score[lo:hi] -= recovered * dc_diff
    return score


def write_sidecar(path, gradient, ply_sha):
    path = Path(path)
    np.savez_compressed(path, version=np.array([1], np.uint32),
                        gradient=gradient, ply_sha256=np.array(ply_sha))
    with np.load(path, allow_pickle=False) as data:
        assert int(data["version"][0]) == 1
        assert data["gradient"].dtype == np.float32
        assert np.array_equal(data["gradient"], gradient)
        assert str(data["ply_sha256"]) == ply_sha
    return path.stat().st_size


def run(scene, arm, fraction):
    start = time.monotonic()
    out = OUT / scene / f"K_{fraction:g}" / arm
    if out.exists():
        raise FileExistsError(f"Preserving existing experiment: {out}")
    out.mkdir(parents=True)
    header, mu, op, sc, q, sh, names = L.read_ply(L.dense_ply(scene))
    initial = len(mu)
    target = int(round(fraction * initial))
    threshold = min(0.1, float(np.median(op)))
    keep = np.nonzero(op >= threshold)[0]
    mu, op, sc, q, sh = mu[keep], op[keep], sc[keep], q[keep], sh[keep]
    stats = from_leaves(mu, sc, q, op, sh)
    pruned = len(mu)
    cap = max(1, int(0.5 * initial))
    cp = CostParams(lam_geo=1.0, lam_sh=1.0)
    rounds = []
    while len(mu) > target:
        round_start = time.monotonic()
        n = len(mu)
        edges = L.knn_undirected_edges(L.knn_indices(mu, k=min(16, n - 1)))
        official = L.edge_costs(edges, mu, sc, q, op, sh, cp)
        score = official if arm == "B" else adjusted_cost(edges, official, sh, stats)
        p = min(n - target, cap)
        pairs = L.greedy_pairs_from_edges(edges, score, N=n, P=p)
        if not len(pairs):
            raise RuntimeError("No finite merge pairs")
        np.save(out / f"round_{len(rounds)}_pairs.npy", pairs)
        old = stats
        used = np.zeros(n, bool)
        used[pairs[:, 0]] = used[pairs[:, 1]] = True
        kept = np.nonzero(~used)[0]
        stats = merge(stats, pairs)
        assert len(stats["weight"]) == n - len(pairs)
        assert np.array_equal(stats["weight"][:len(kept)], old["weight"][kept])
        mu, sc, q, op, sh = L.merge_pairs(mu, sc, q, op, sh, pairs)
        assert len(mu) == len(stats["weight"])
        rounds.append(dict(n_before=n, edges=len(edges), pairs=len(pairs),
                           pairs_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
                           seconds=time.monotonic() - round_start))
        print(scene, arm, fraction, "round", len(rounds) - 1, n, "->", len(mu), flush=True)
    op = np.clip(op, 0, 1).astype(np.float32)
    ply = out / "point_cloud.ply"
    L.store_ply(str(ply), header, mu, op, sc, q, sh, names)
    ply_sha = sha(ply)
    if arm == "B":
        official_path = Path(L.S1) / "runs" / scene / f"A_{fraction:g}" / "point_cloud.ply"
        assert official_path.exists(), official_path
        assert ply_sha == sha(official_path), "Official replay differs from existing NanoGS PLY"
    gradient = local_gradient(stats, q)
    assert gradient.shape == (target, 3, 2) and np.isfinite(gradient).all()
    sidecar = out / "shading_v1.npz"
    sidecar_bytes = write_sidecar(sidecar, gradient, ply_sha)
    result = dict(scene=scene, arm=arm, fraction=fraction, initial=initial,
                  pruned=pruned, count=target, actual_count=len(mu), rounds=rounds,
                  ply_sha256=ply_sha, ply_bytes=ply.stat().st_size,
                  sidecar_bytes=sidecar_bytes,
                  total_bytes=ply.stat().st_size + sidecar_bytes,
                  encode_seconds=time.monotonic() - start,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
                  gradient_nonzero=int(np.any(gradient != 0, axis=(1, 2)).sum()),
                  sidecar_version=1)
    with open(out / "encode.json", "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({k: result[k] for k in
                      ("scene", "arm", "fraction", "count", "total_bytes",
                       "encode_seconds", "peak_rss_gib", "gradient_nonzero")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("bicycle", "garden", "room"))
    parser.add_argument("arm", choices=("B", "C"))
    parser.add_argument("fraction", type=float, choices=(.1, .25))
    args = parser.parse_args()
    run(args.scene, args.arm, args.fraction)
