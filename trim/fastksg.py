"""Kraskov-Stoegbauer-Grassberger mutual information (method 1, Chebyshev norm) -- the estimator family used by
sklearn's mutual_info_regression, without the per-call overhead. Drop-in for fast.mine(mi=...); not bit-identical
to sklearn (omits its tie-breaking jitter)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma


def mi(x, y, n_neighbors=3):
    n = x.shape[0]
    if n <= n_neighbors:
        return 0.0
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    xy = np.hstack((x, y))
    radius = np.nextafter(cKDTree(xy).query(xy, k=n_neighbors + 1, p=np.inf)[0][:, -1], 0)
    nx = cKDTree(x).query_ball_point(x, radius, p=np.inf, return_length=True) - 1
    ny = cKDTree(y).query_ball_point(y, radius, p=np.inf, return_length=True) - 1
    return max(0.0, float(digamma(n) + digamma(n_neighbors) - np.mean(digamma(nx + 1) + digamma(ny + 1))))
