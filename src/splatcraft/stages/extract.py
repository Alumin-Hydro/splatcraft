"""Stage 4: Extract — reconstruct a surface mesh from the trained Gaussians.

Gaussian centers form a dense, noisy point cloud. We keep the opaque ones, estimate
normals, run screened Poisson reconstruction, trim the low-confidence shell Poisson
inevitably balloons around the outside, then decimate to the target budget.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.splat_ply import read_means_and_opacity

log = logging.getLogger(__name__)

# Poisson extrapolates a closed surface far past the actual samples; vertices in the
# lowest-density tail are that artifact, not geometry.
DENSITY_QUANTILE = 0.05

# Poisson normal estimation gets expensive well before this, and the extra points add
# no surface detail.
MAX_POINTS = 1_500_000

MIN_POINTS = 100


def extract_mesh(cfg: SplatCraftConfig) -> Path | None:
    """Extract a surface mesh from the trained Gaussians.

    Returns the path to mesh.obj, or None if there was nothing to reconstruct.
    """
    cfg.ensure_dirs()
    import open3d as o3d

    gaussians_ply = cfg.gaussians_dir / "gaussians.ply"
    if not gaussians_ply.exists():
        raise FileNotFoundError(f"Gaussians not found at {gaussians_ply}")

    mesh_path = cfg.mesh_dir / "mesh.obj"
    # Drop any mesh from a previous run up front. Every exit below other than a
    # successful write means "this run produced no mesh", and the only way for the
    # stages after us to tell that apart from "a previous run produced one" is for
    # the file to be gone.
    mesh_path.unlink(missing_ok=True)

    xyz, alpha = read_means_and_opacity(gaussians_ply)
    log.info("Loaded %d Gaussians", len(xyz))

    points = xyz[alpha > cfg.mesh_opacity_threshold]
    log.info(
        "Kept %d Gaussians with alpha > %.3f (dropped %d)",
        len(points), cfg.mesh_opacity_threshold, len(xyz) - len(points),
    )

    if len(points) < MIN_POINTS:
        log.warning(
            "Only %d Gaussians above the opacity threshold -- too sparse to "
            "reconstruct a surface. Skipping mesh.",
            len(points),
        )
        return None

    if len(points) > MAX_POINTS:
        stride = len(points) // MAX_POINTS + 1
        points = points[::stride]
        log.info("Subsampled to %d points for reconstruction", len(points))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Poisson needs oriented normals; unoriented ones produce an inside-out surface.
    log.info("Estimating normals")
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pcd.orient_normals_consistent_tangent_plane(k=15)

    # That leaves the normals mutually consistent but the *global* sign undetermined:
    # it propagates outward from one seed over an MST, and a Gaussian cloud always has
    # floaters, so the seed can land on one and hand the whole object the inward sign.
    # Settle the one remaining bit by voting against the centroid.
    #
    # Do not try to detect this after the fact from the mesh's signed volume -- the
    # floaters contribute their own closed volumes and swamp it.
    normals = np.asarray(pcd.normals)
    centered = points - points.mean(axis=0)
    if np.einsum("ij,ij->i", normals, centered).sum() < 0:
        log.info("Normals resolved inward; flipping to face outward")
        pcd.normals = o3d.utility.Vector3dVector(-normals)

    log.info("Poisson reconstruction (depth=%d)", cfg.poisson_depth)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=cfg.poisson_depth,
    )

    densities = np.asarray(densities)
    if densities.size:
        cutoff = np.quantile(densities, DENSITY_QUANTILE)
        before = len(mesh.triangles)
        mesh.remove_vertices_by_mask(densities < cutoff)
        log.info(
            "Trimmed low-density shell: %d -> %d triangles",
            before, len(mesh.triangles),
        )

    if len(mesh.triangles) == 0:
        log.warning("Poisson reconstruction produced no geometry. Skipping mesh.")
        return None

    if len(mesh.triangles) > cfg.target_face_count:
        log.info(
            "Decimating %d -> %d triangles",
            len(mesh.triangles), cfg.target_face_count,
        )
        mesh = mesh.simplify_quadric_decimation(cfg.target_face_count)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    if not o3d.io.write_triangle_mesh(str(mesh_path), mesh):
        raise RuntimeError(f"Failed to write mesh to {mesh_path}")

    log.info(
        "Mesh saved to %s (%d vertices, %d triangles)",
        mesh_path, len(mesh.vertices), len(mesh.triangles),
    )
    return mesh_path
