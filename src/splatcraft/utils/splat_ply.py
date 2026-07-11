"""Reading the 3D Gaussian Splatting .ply format.

Written by nerfstudio's `ns-export gaussian-splat`, and read by the VRChat splat
renderers. Properties: x,y,z  nx,ny,nz  f_dc_0..2 (or red,green,blue)  f_rest_*
opacity  scale_0..2  rot_0..3.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData

# Properties that distinguish a Gaussian splat from an ordinary point cloud.
# COLMAP's sparse_pc.ply, for instance, has x/y/z but none of these.
REQUIRED_PROPERTIES = ("opacity", "scale_0", "rot_0")


def _vertex_element(path: Path) -> "PlyData":
    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        raise ValueError(f"{path} has no 'vertex' element; not a Gaussian splat .ply")
    return ply


def validate_gaussian_ply(path: Path) -> int:
    """Check the file really is a 3DGS splat. Returns the Gaussian count."""
    ply = _vertex_element(path)
    vertex = ply["vertex"]
    present = set(vertex.data.dtype.names or ())

    missing = [p for p in REQUIRED_PROPERTIES if p not in present]
    if missing:
        raise ValueError(
            f"{path} is missing Gaussian properties {missing}. "
            f"This looks like a plain point cloud, not a 3DGS splat."
        )

    count = len(vertex.data)
    if count == 0:
        raise ValueError(f"{path} contains 0 Gaussians.")
    return count


def count_gaussians(path: Path) -> int:
    """Number of Gaussians in the .ply, or 0 if it can't be read."""
    try:
        return len(_vertex_element(path)["vertex"].data)
    except (OSError, ValueError):
        return 0


def read_means_and_opacity(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz [N,3], alpha [N]) with opacity mapped through the sigmoid.

    The .ply stores `opacity` as the raw pre-activation logit, so it must be passed
    through a sigmoid before it can be compared against an alpha threshold.
    """
    vertex = _vertex_element(path)["vertex"].data

    xyz = np.stack(
        [np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])],
        axis=1,
    ).astype(np.float64)

    logit = np.asarray(vertex["opacity"], dtype=np.float64).reshape(-1)
    alpha = 1.0 / (1.0 + np.exp(-logit))

    return xyz, alpha
