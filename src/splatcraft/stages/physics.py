"""Stage 5: Physics — convex decomposition collision body via CoACD.

A Poisson mesh is far too dense and concave to hand a physics engine. CoACD approximates
it with a union of convex hulls, which is what a collider actually wants.

CoACD only takes its fast path on a watertight mesh. Ours never is: trimming the
low-density shell in Stage 4 leaves an open surface, so CoACD falls back to an internal
voxel remesh and can grind for many minutes -- and no combination of threshold,
resolution or max_convex_hull meaningfully changes that (measured). So we cap it from the
outside and degrade to a convex hull rather than let it stall a build.

**This stage currently buys the world nothing, and that is measured, not suspected.**
On 2026-07-13 we imported its output into Unity 2022.3.22f1 for the first time. The .obj
carries 32 `o hull_N` groups, and Unity collapsed every one of them into a single mesh:
its OBJ importer splits on *material*, not on object group -- exactly as trimesh does.
So the decomposition cannot reach Unity through this file format at all, and the minutes
CoACD spends are spent for nothing.

Three ways out, none of them chosen yet:
  - Write each hull to its own collision_NN.obj. Unity imports each as a separate asset,
    and each takes a MeshCollider with Convex ticked. Clunky but it works today.
  - Export .fbx or .glb instead, which preserve a hierarchy.
  - Drop the stage. VRChat allows *non-convex* MeshColliders on world geometry, so for a
    static world a MeshCollider straight on mesh.obj is simpler and exact, and convex
    decomposition is only worth its cost for things that move or get picked up.
The third is very likely the right answer for the world this pipeline builds.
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
    #
    # Export them as a Scene, one named node per hull, so the .obj at least *carries* the
    # decomposition as `o hull_N` groups rather than melting it into one lump the way
    # trimesh.util.concatenate used to. Be clear about what this does and does not buy:
    # Unity throws the groups away on import (see the module docstring), so this does not
    # give you per-hull colliders today. It keeps the information in the file for whichever
    # of the three ways out we take.
    scene = trimesh.Scene()
    for i, (v, f) in enumerate(parts):
        scene.add_geometry(
            trimesh.Trimesh(vertices=v, faces=f),
            node_name=f"hull_{i}",
            geom_name=f"hull_{i}",
        )
    out = Path(out_path)
    out.write_text(scene.export(file_type="obj"), encoding="utf-8")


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

    # Count the groups in the file itself. trimesh cannot tell us -- its OBJ loader splits
    # on material, not on `o`, so it merges the hulls straight back into the single lump
    # they were written out to avoid, whatever flags you pass it. Unity does the same, which
    # is why the warning below is a warning and not a set of instructions.
    hulls = sum(1 for line in path.read_text().splitlines() if line.startswith("o "))
    triangles = len(trimesh.load(str(path), force="mesh").faces)

    if hulls > 1:
        log.warning(
            "%s saved to %s (%d hulls, %d triangles), but Unity merges `o` groups on "
            "import -- you will get one concave collider, not %d convex ones. For a static "
            "world, put a MeshCollider on mesh.obj instead and skip this stage.",
            what, path, hulls, triangles, hulls,
        )
    else:
        log.info("%s saved to %s (%d triangles)", what, path, triangles)
