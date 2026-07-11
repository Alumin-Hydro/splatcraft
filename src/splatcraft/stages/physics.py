"""Stage 5: Physics — convex decomposition collision body via CoACD.

A Poisson mesh is far too dense and concave to hand a physics engine. CoACD approximates
it with a union of convex hulls, which is what a collider actually wants.

CoACD only takes its fast path on a watertight mesh. Ours never is: trimming the
low-density shell in Stage 4 leaves an open surface, so CoACD falls back to an internal
voxel remesh and can grind for many minutes -- and no combination of threshold,
resolution or max_convex_hull meaningfully changes that (measured). So we cap it from the
outside and degrade to a convex hull rather than let it stall a build.
"""

from __future__ import annotations

import logging
import multiprocessing
from pathlib import Path

from splatcraft.config import SplatCraftConfig

log = logging.getLogger(__name__)


def _coacd_worker(mesh_path: str, out_path: str, threshold: float, max_hulls: int) -> None:
    """Run CoACD and write the combined hulls. Runs in a separate, killable process."""
    import coacd
    import numpy as np
    import trimesh

    coacd.set_log_level("error")  # otherwise it prints thousands of progress lines

    mesh = trimesh.load(mesh_path, force="mesh")
    parts = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int32),
        ),
        threshold=threshold,
        max_convex_hull=max_hulls,
    )
    if not parts:
        raise RuntimeError("CoACD returned no hulls")

    # CoACD hands back raw (vertices, faces) arrays, not meshes.
    hulls = [trimesh.Trimesh(vertices=v, faces=f) for v, f in parts]
    trimesh.util.concatenate(hulls).export(out_path)


def generate_physics(cfg: SplatCraftConfig) -> Path | None:
    """Generate a collision mesh from mesh.obj. Returns collision.obj, or None if skipped.

    Physics is a nice-to-have: a failure here should cost you the collider, not the run.
    """
    cfg.ensure_dirs()

    mesh_path = cfg.mesh_dir / "mesh.obj"
    if not mesh_path.exists():
        log.warning("No mesh found at %s, skipping physics", mesh_path)
        return None

    collision_path = cfg.mesh_dir / "collision.obj"
    if collision_path.exists():
        collision_path.unlink()

    if _try_coacd(mesh_path, collision_path, cfg):
        return collision_path

    return _convex_hull_fallback(mesh_path, collision_path)


def _try_coacd(mesh_path: Path, collision_path: Path, cfg: SplatCraftConfig) -> bool:
    """Run CoACD under a hard timeout. Returns True if it produced a collider."""
    log.info(
        "Decomposing into convex hulls (max %d, timeout %ds)",
        cfg.max_convex_hulls, cfg.coacd_timeout_s,
    )

    # spawn (not fork) so this behaves identically on Windows and POSIX.
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_coacd_worker,
        args=(str(mesh_path), str(collision_path),
              cfg.coacd_threshold, cfg.max_convex_hulls),
        daemon=True,
    )
    proc.start()
    proc.join(cfg.coacd_timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        log.warning(
            "CoACD exceeded its %ds budget; falling back to a convex hull. "
            "Raise coacd_timeout_s if you want to wait it out.",
            cfg.coacd_timeout_s,
        )
        return False

    if proc.exitcode != 0 or not collision_path.exists():
        log.warning("CoACD failed (exit %s); falling back to a convex hull", proc.exitcode)
        return False

    _log_result("CoACD collider", collision_path)
    return True


def _convex_hull_fallback(mesh_path: Path, collision_path: Path) -> Path | None:
    """A single convex hull. Crude for concave props, but instant and always valid."""
    import trimesh

    try:
        mesh = trimesh.load(str(mesh_path), force="mesh")
        mesh.convex_hull.export(str(collision_path))
    except Exception as e:
        log.warning("Convex hull fallback failed (%s); shipping without a collider", e)
        return None

    _log_result("Convex hull collider", collision_path)
    return collision_path


def _log_result(what: str, path: Path) -> None:
    import trimesh

    mesh = trimesh.load(str(path), force="mesh")
    log.info("%s saved to %s (%d triangles)", what, path, len(mesh.faces))
