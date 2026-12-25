# RotICP

Official implementation of [RotICP: A Spherical-Based Distance Algorithm for Rotation Search and Point Cloud Registration](https://ieeexplore.ieee.org/abstract/document/10328116) (IEEE IAVVC 2023).

RotICP aligns two 3D point clouds that differ by a rotation with unknown correspondences. It is an ICP-based method which uses a spherical-based distance measure in both the correspondence search and transformation estimation steps, which is superior for the rotation-only registration problem. The novel distance used by RotICP is:

```math
d(x,y) =
\left|\lVert x\rVert - \lVert y\rVert\right|
+ \frac{\pi}{2}\left(1 - \frac{x^\top y}{\lVert x\rVert\,\lVert y\rVert}\right).
```

RotICP has a substantially better success rate than standard ICP in the rotation-only problem, due to its distance measure being specifically tailored to capture the "rotational closeness".

## Installation

Use Python 3.8 or newer with development headers and a C++14 compiler.
From the repository root on Linux or macOS, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Use in Python

Pass NumPy arrays of shape `(3, N)` with one point per column. The clouds
can have different numbers of points. For RotICP, exclude points at the origin.

```python
import roticp
import icp

R, iterations = roticp.register(source, target)
aligned = R @ source

R, t, iterations = icp.register(source, target)
aligned = R @ source + t[:, None]
```

Both methods default to `max_iter=100`, `mse_threshold=0.001` and `trim=1.0`.
For partial overlap, `trim=0.75` keeps the closest 75% of matches at each iteration.
Run `python demo.py` for a standalone synthetic example.

## Run from the command line

```text
run_registration <icp|roticp> <source.xyz> <target.xyz>
```

Each XYZ file is plain text with one point per line and three whitespace-separated
coordinates `x y z`. The command prints the source-to-target rotation, translation,
iteration count and nearest-neighbor RMSE. This last number is the root mean
square of the Euclidean distances from aligned source points to their nearest
target points. Both methods use the same evaluation.

### Stanford Bunny example

The two files contain 4,167 points each. The target is the source rotated
by 98.82° about an axis through the origin, with zero translation.
Run both methods from the repository root.

```sh
run_registration icp examples/bunny_source.xyz examples/bunny_target.xyz
run_registration roticp examples/bunny_source.xyz examples/bunny_target.xyz
```

| Method | Iterations | Nearest-neighbor RMSE | Rotation error |
| --- | ---: | ---: | ---: |
| ICP | 33 | 0.506498 | 74.93° |
| RotICP | 16 | 0.000000 | 0.00° |

ICP converges to an incorrect alignment on this pair. RotICP recovers the
known rotation to floating-point precision. The rotation error in the table
compares each estimate with the rotation used to create the target.

The example uses a scaled sample of the [Stanford Bunny](https://graphics.stanford.edu/data/3Dscanrep/#bunny)
from the Stanford Computer Graphics Laboratory.

The C++ Ball Tree includes code adapted from scikit-learn.
See [the scikit-learn license](NOTICE.scikit-learn).

## Citation

If you find this work useful, please cite our paper.

```bibtex
@inproceedings{ahmic2023roticp,
  author    = {Ahmic, Kenan and Tahirovic, Adnan and Watzenig, Daniel and Stolz, Michael},
  title     = {{RotICP}: A Spherical-Based Distance Algorithm for Rotation Search and Point Cloud Registration},
  booktitle = {2023 IEEE International Automated Vehicle Validation Conference (IAVVC)},
  year      = {2023},
  publisher = {IEEE},
  doi       = {10.1109/IAVVC57316.2023.10328116}
}
```
