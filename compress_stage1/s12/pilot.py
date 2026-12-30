"""Analytic edge pilot, using the official NanoGS graph and scoring.

Run from compress_stage1 after sourcing env.sh. Output is a CSV and JSON report.
This pilot measures whether an output splat can retain source colour variation;
it does not render a shaded Gaussian.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from shaded import fit_pair


def covariance(scales, quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    rotation = np.array([
        [1 - 2 * (y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return (rotation * (scales * scales)) @ rotation.T


def sample_edges(scene, n, seed):
    sys.path.insert(0, os.path.join(HERE, '..', 's7'))
    import mlib as L
    hdr, mu, op, sc, q, sh, names = L.read_ply(L.dense_ply(scene))
    mu, sc, q, op, sh = L.prune_by_opacity(mu, sc, q, op, sh, L.NANOGS['opacity_threshold'])
    edges = L.knn_undirected_edges(L.knn_indices(mu, k=16))
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(edges), size=min(n, len(edges)), replace=False))
    edges = edges[selected]
    cost = L.edge_costs(edges, mu, sc, q, op, sh, L.CostParams(lam_geo=1.0, lam_sh=1.0))
    return mu, sc, q, op, sh, edges, cost


def run(scene, output, n, seed, byte_penalty):
    start = time.monotonic()
    mu, sc, q, op, sh, edges, cost = sample_edges(scene, n, seed)
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, f'{scene}_edges.csv')
    rows = []
    # 3DGS raw SH DC is proportional to linear colour. Its constant offset cancels
    # in the difference and can be kept in the original units for the cost.
    for (i, j), official in zip(edges, cost):
        indices = [int(i), int(j)]
        cov = np.stack([covariance(sc[k], q[k]) for k in indices])
        mass = op[indices] * np.prod(sc[indices], axis=1)
        fit = fit_pair(mu[indices], cov, sh[indices, :3], mass)
        dc_difference = float(np.sum((sh[i, :3] - sh[j, :3]) ** 2))
        recovered = 0.0 if fit['flat_error'] <= 1e-20 else max(0.0, min(1.0, 1 - fit['shaded_error'] / fit['flat_error']))
        # The official cost already contains ||full SH_i - full SH_j||^2 with lam_sh=1.
        # Discount only the DC term explained by an actual shaded output.
        shaded_cost = float(official) - recovered * dc_difference + byte_penalty * 6
        rows.append(dict(i=i, j=j, official_cost=official, shaded_cost=shaded_cost,
                         flat_error=fit['flat_error'], shaded_error=fit['shaded_error'],
                         recovered_fraction=recovered, dc_difference=dc_difference,
                         gradient_norm=np.linalg.norm(fit['gradient'])))
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    finite = [r for r in rows if np.isfinite(r['shaded_cost'])]
    result = dict(scene=scene, input_edges=len(rows), finite_edges=len(finite),
                  mean_recovered_fraction=float(np.mean([r['recovered_fraction'] for r in finite])),
                  mean_shaded_error=float(np.mean([r['shaded_error'] for r in finite])),
                  seconds=time.monotonic() - start, byte_penalty=byte_penalty, csv=path,
                  interpretation='Candidate diagnostic only; no textured rasterizer or full-scene PSNR')
    with open(os.path.join(output, f'{scene}_summary.json'), 'w') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


def smoke():
    means = np.array([[-.5, 0, 0], [.5, 0, 0]])
    cov = np.repeat(np.diag([.04, .02, .01])[None], 2, axis=0)
    colour = np.array([[.1, .2, .2], [.9, .2, .2]])
    fit = fit_pair(means, cov, colour, [1, 1])
    assert fit['shaded_error'] < fit['flat_error']
    assert np.linalg.norm(fit['gradient'] @ np.array([1., 0., 0.])) > 0
    same = fit_pair(means, cov, np.repeat(colour[:1], 2, axis=0), [1, 1])
    assert np.linalg.norm(same['gradient']) < 1e-10
    overlap = fit_pair(np.zeros((2, 3)), cov, colour, [1, 1])
    assert np.linalg.norm(overlap['gradient']) < 1e-10
    print(json.dumps(dict(smoke='passed', flat_error=fit['flat_error'], shaded_error=fit['shaded_error'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', choices=['smoke', 'bicycle', 'garden', 'room'])
    p.add_argument('--output', default=os.path.join(HERE, 'results'))
    p.add_argument('--edges', type=int, default=3000)
    p.add_argument('--seed', type=int, default=20261228)
    p.add_argument('--byte-penalty', type=float, default=0)
    args = p.parse_args()
    if args.scene == 'smoke': smoke()
    else: run(args.scene, args.output, args.edges, args.seed, args.byte_penalty)
