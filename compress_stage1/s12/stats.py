"""Mass-weighted leaf colour moments carried through NanoGS pair merges.

All colour quantities are raw SH DC coefficients.  The original leaves have
constant colour; later spatial gradients are fitted from their accumulated
moments, so repeated merges do not discard any colour covariance.
"""
import numpy as np
from nanogs.utils.splat_utils import sigma_from_scale_quat_batch, quat_to_rotmat_batch

FIELDS = ("weight", "mean", "cov", "colour", "cross", "variance", "residual")


def from_leaves(mu, sc, q, op, sh):
    weight = (2 * np.pi) ** 1.5 * op.astype(np.float64) * np.prod(sc.astype(np.float64), axis=1) + 1e-12
    n = len(mu)
    return dict(
        weight=weight,
        mean=mu.astype(np.float64),
        cov=sigma_from_scale_quat_batch(sc, q).astype(np.float64),
        colour=sh[:, :3].astype(np.float64),
        cross=np.zeros((n, 3, 3), np.float64),
        variance=np.zeros(n, np.float64),
        residual=np.zeros(n, np.float64),
    )


def union(stats, i, j):
    wi, wj = stats["weight"][i], stats["weight"][j]
    weight = wi + wj
    pi, pj = wi / weight, wj / weight
    mi, mj = stats["mean"][i], stats["mean"][j]
    fi, fj = stats["colour"][i], stats["colour"][j]
    mean = pi[:, None] * mi + pj[:, None] * mj
    colour = pi[:, None] * fi + pj[:, None] * fj
    di, dj = mi - mean, mj - mean
    ci, cj = fi - colour, fj - colour
    cov = (pi[:, None, None] * (stats["cov"][i] + di[:, :, None] * di[:, None, :]) +
           pj[:, None, None] * (stats["cov"][j] + dj[:, :, None] * dj[:, None, :]))
    cross = (pi[:, None, None] * (stats["cross"][i] + ci[:, :, None] * di[:, None, :]) +
             pj[:, None, None] * (stats["cross"][j] + cj[:, :, None] * dj[:, None, :]))
    variance = (pi * (stats["variance"][i] + np.sum(ci * ci, axis=1)) +
                pj * (stats["variance"][j] + np.sum(cj * cj, axis=1)))
    return dict(weight=weight, mean=mean, cov=cov, colour=colour,
                cross=cross, variance=variance)


def fit(moments, gradient=False, regularizer=1e-5):
    eigen, basis = np.linalg.eigh(moments["cov"])
    tangent = basis[:, :, 1:]
    projected = np.einsum("nij,njk->nik", moments["cross"], tangent)
    scale = np.maximum(np.sum(eigen[:, 1:], axis=1) / 2, 1e-16)
    denom = eigen[:, 1:] + regularizer * scale[:, None]
    coeff = projected / denom[:, None, :]
    improvement = np.sum(2 * coeff * projected - coeff * coeff * eigen[:, None, 1:], axis=(1, 2))
    residual = np.maximum(0, moments["variance"] - improvement)
    out = {"residual": residual, "flat_error": moments["variance"]}
    if gradient:
        out["gradient"] = np.einsum("nik,njk->nij", coeff, tangent)
    return out


def merge(stats, pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    used = np.zeros(len(stats["weight"]), bool)
    used[i] = used[j] = True
    keep = np.nonzero(~used)[0]
    parent = union(stats, i, j)
    parent["residual"] = fit(parent)["residual"]
    return {key: np.concatenate((stats[key][keep], parent[key]), axis=0) for key in FIELDS}


def local_gradient(stats, q, chunk=100_000):
    """Store six coefficients in the exported quaternion's first two axes."""
    result = np.empty((len(q), 3, 2), np.float32)
    for lo in range(0, len(q), chunk):
        hi = min(lo + chunk, len(q))
        gradient = fit({k: v[lo:hi] for k, v in stats.items()}, gradient=True)["gradient"]
        rot = quat_to_rotmat_batch(q[lo:hi]).astype(np.float64)
        result[lo:hi] = np.einsum("nij,njk->nik", gradient, rot[:, :, :2]).astype(np.float32)
    return result
