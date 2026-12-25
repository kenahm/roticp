"""Register two XYZ point clouds from the command line."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import icp
import roticp


def load_xyz(path):
    """Read one x y z triplet per row and return points in columns."""
    try:
        points = np.loadtxt(path, ndmin=2)
    except ValueError as exc:
        raise ValueError(f"{path}: expected numeric XYZ data") from exc
    if points.shape[1] != 3 or not points.size:
        raise ValueError(f"{path}: expected one x y z triplet per line")
    return points.T


def main():
    parser = argparse.ArgumentParser(
        description="Align a source cloud to a target cloud using ICP or RotICP."
    )
    parser.add_argument("method", choices=("icp", "roticp"))
    parser.add_argument("source", type=Path, help="source XYZ file")
    parser.add_argument("target", type=Path, help="target XYZ file")
    args = parser.parse_args()

    try:
        source = load_xyz(args.source)
        target = load_xyz(args.target)
        if args.method == "icp":
            R, t, iterations = icp.register(source, target)
        else:
            R, iterations = roticp.register(source, target)
            t = np.zeros(3)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    # Evaluate both methods with the same Euclidean residual after registration.
    aligned = R @ source + t[:, None]
    distances, _ = cKDTree(target.T).query(aligned.T)
    rmse = np.sqrt(np.mean(distances ** 2))

    print("Rotation:")
    print(R)
    print("Translation:", t)
    print(f"Iterations: {iterations}")
    print(f"Nearest-neighbor RMSE: {rmse:.6f}")


if __name__ == "__main__":
    main()
