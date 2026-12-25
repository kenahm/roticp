"""Rigid point-to-point ICP for 3D point clouds."""

import numpy as np

from _roticp_tree import BallTree
from roticp import _cloud, _fit_rotation, _inlier_count


def _fit_transform(X, Y):
    """Fit a rigid transformation to matched points stored in columns."""
    x_mean = np.mean(X, axis=1)[:, None]
    y_mean = np.mean(Y, axis=1)[:, None]
    R = _fit_rotation(X - x_mean, Y - y_mean)
    t = y_mean - R @ x_mean
    return R, t


def register(source, target, *, max_iter=100, mse_threshold=0.001, trim=1.0):
    """Return the rotation, translation and iteration count for rigid ICP.

    Each cloud has shape (3, N) with one point per column. Apply the result
    as R @ source + t[:, None]. The closest fraction 'trim' of Euclidean
    matches determines the fit and the MSE at each iteration.
    """
    source = _cloud(source, "source", allow_origin=True)
    target = _cloud(target, "target", allow_origin=True)
    num_inliers = _inlier_count(source.shape[1], trim)

    tree = BallTree(target.T, spherical=False)
    H_est = np.eye(4)
    iterations = 0
    mse = change = 1e7

    while iterations < max_iter and change > mse_threshold:
        _, indices = tree.query(source.T)
        matched = target[:, indices]
        # Preserve the experimental ordering even when all matches are kept.
        squared_distances = ((source - matched) ** 2).sum(axis=0)
        keep = np.argsort(squared_distances)[:num_inliers]
        X = source[:, keep]
        Y = matched[:, keep]

        previous = mse
        mse = np.mean(np.sum(np.square(X - Y), axis=0))
        change = abs(mse - previous)

        Ri, ti = _fit_transform(X, Y)
        Hi = np.eye(4)
        Hi[:3, :3] = Ri
        Hi[:3, 3] = ti[:, 0]
        source = ti + Ri @ source
        H_est = Hi @ H_est
        iterations += 1

    return H_est[:3, :3], H_est[:3, 3], iterations
