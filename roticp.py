"""Rotation-only registration of 3D point clouds."""

import numpy as np

from _roticp_tree import BallTree


def _fit_rotation(X, Y):
    """Fit a rotation about the origin to matched vectors in columns."""
    H = X @ Y.T
    U, _, Vt = np.linalg.svd(H)
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        # Correct the reflection along the smallest singular direction.
        Vt[-1, :] *= -1
        R = (U @ Vt).T
    return R


def _cloud(points, name, *, allow_origin=False):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != 3 or not points.shape[1]:
        raise ValueError(f"{name} must be a nonempty 3 x N array")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite values")
    if not allow_origin and np.any(np.all(points == 0, axis=0)):
        raise ValueError(f"{name} must contain finite, nonzero vectors")
    return points


def _inlier_count(size, trim):
    if not 0 < trim <= 1:
        raise ValueError("trim must be in (0, 1]")
    num_inliers = int(np.floor(trim * size))
    if not num_inliers:
        raise ValueError("trim must retain at least one match")
    return num_inliers


def register(source, target, *, max_iter=100, mse_threshold=0.001, trim=1.0):
    """Return the rotation from source to target and the iteration count.

    Each cloud has shape (3, N) with one point per column. The clouds may
    have different sizes. Keep the closest fraction 'trim' of matches and
    stop when the absolute change in matched-point MSE is at most mse_threshold.
    """
    source = _cloud(source, "source")
    target = _cloud(target, "target")
    num_inliers = _inlier_count(source.shape[1], trim)

    tree = BallTree(target.T, spherical=True)
    R_est = np.eye(3)
    iterations = 0
    mse = change = 1e7

    while iterations < max_iter and change > mse_threshold:
        distances, indices = tree.query(source.T)
        keep = np.argsort(distances)[:num_inliers]
        X = source[:, keep]
        Y = target[:, indices[keep]]

        # Measure convergence before normalizing the matched points.
        previous = mse
        mse = np.mean(np.sum(np.square(X - Y), axis=0))
        change = abs(mse - previous)

        X = X / np.linalg.norm(X, axis=0)
        Y = Y / np.linalg.norm(Y, axis=0)
        Ri = _fit_rotation(X, Y)
        source = Ri @ source
        R_est = Ri @ R_est
        iterations += 1

    return R_est, iterations
