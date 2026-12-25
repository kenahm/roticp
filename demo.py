"""Recover a known rotation from two unordered point clouds."""

import numpy as np
from scipy.spatial.transform import Rotation

from roticp import register


def compute_avg_euler_angles_error(R_gt, R_est):
    """Mean absolute wrapped xyz Euler angle error, in degrees."""
    gt = Rotation.from_matrix(R_gt).as_euler("xyz")
    est = Rotation.from_matrix(R_est).as_euler("xyz")
    # Wrap in radians before converting the mean error to degrees.
    diff = np.minimum((gt - est) % (2 * np.pi), (est - gt) % (2 * np.pi))
    return np.rad2deg(np.mean(diff))


def main():
    rng = np.random.default_rng(42)
    source = rng.normal(size=(3, 500))
    R_gt = Rotation.from_euler("xyz", [15, -10, 20], degrees=True).as_matrix()
    target = R_gt @ source[:, rng.permutation(source.shape[1])]

    R, iterations = register(source, target)
    print("Estimated rotation")
    print(R)
    print(f"Iterations: {iterations}")
    print(f"Mean Euler angle error: {compute_avg_euler_angles_error(R_gt, R):.6f} degrees")
    np.testing.assert_allclose(R, R_gt, atol=1e-10)


if __name__ == "__main__":
    main()
