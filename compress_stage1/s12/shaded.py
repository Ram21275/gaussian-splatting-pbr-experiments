"""Training-free spatial colour fit for a proposed NanoGS binary merge.

The feature is a colour gradient over the merged Gaussian's local 2D footprint.
Sufficient statistics are carried across rounds, including gradients already fitted.
"""
import numpy as np


def fit_pair(mu, sigma, rgb, weights, gradients=None, regularizer=1e-5):
    """Return merged mean/covariance, colour mean, gradient and analytic MSE.

    mu (2,3), sigma (2,3,3), rgb (2,3), gradients (2,3,3).
    Colour model of each input is rgb_i + gradients_i @ (x - mu_i).
    weights are nonnegative integrated masses of the input kernels.
    """
    mu = np.asarray(mu, np.float64)
    sigma = np.asarray(sigma, np.float64)
    rgb = np.asarray(rgb, np.float64)
    w = np.asarray(weights, np.float64)
    if gradients is None:
        gradients = np.zeros((2, 3, 3), np.float64)
    gradients = np.asarray(gradients, np.float64)
    if mu.shape != (2, 3) or sigma.shape != (2, 3, 3) or rgb.shape != (2, 3) or gradients.shape != (2, 3, 3):
        raise ValueError('Expected two 3D means, covariances, RGB vectors and 3x3 gradients')
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('Invalid mixture masses')
    w /= w.sum()
    centre = w @ mu
    colour = w @ rgb
    offset = mu - centre
    spatial_cov = np.einsum('i,ijk->jk', w, sigma) + np.einsum('i,ij,ik->jk', w, offset, offset)
    # E[(C-colour)(X-centre)^T] includes variation already encoded within inputs.
    cross = np.einsum('i,ijk->jk', w, np.matmul(gradients, sigma))
    cross += np.einsum('i,ij,ik->jk', w, rgb - colour, offset)
    colour_var = np.einsum('i,ij,ij->', w, rgb - colour, rgb - colour)
    colour_var += np.einsum('i,ijk,ikl,ijl->', w, gradients, sigma, gradients)
    eig, basis = np.linalg.eigh(spatial_cov)
    # A 3D Gaussian projects to a 2D footprint. The small eigenvector is normal.
    tangent = basis[:, 1:]
    cross_2d = cross @ tangent
    cov_2d = tangent.T @ spatial_cov @ tangent
    ridge = regularizer * max(float(np.trace(cov_2d) / 2), 1e-16)
    grad_2d = np.linalg.solve(cov_2d + ridge * np.eye(2), cross_2d.T).T
    gradient = grad_2d @ tangent.T
    residual = max(0.0, colour_var - 2 * np.sum(gradient * cross) + np.trace(gradient @ spatial_cov @ gradient.T))
    return dict(mu=centre, covariance=spatial_cov, rgb=colour, gradient=gradient,
                flat_error=float(colour_var), shaded_error=float(residual), normal=basis[:, 0])


def projected_colour(fit, xyz, lo=0.0, hi=1.0):
    xyz = np.asarray(xyz, np.float64)
    return np.clip(fit['rgb'] + (xyz - fit['mu']) @ fit['gradient'].T, lo, hi)
