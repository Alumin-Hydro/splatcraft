"""Stage 6: Package — bundle everything into a VRChat-ready package."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.splat_ply import count_gaussians
from splatcraft.utils.vrchat import Platform, WorldAssetReport, report_world_asset

log = logging.getLogger(__name__)

# The mesh's material and texture are referenced from mesh.obj by relative name, so they
# only work if all three travel together.
MESH_FILES = ("mesh.obj", "mesh.mtl", "albedo.png")


def package_vrchat(cfg: SplatCraftConfig) -> Path:
    """Create a VRChat package directory with all assets.

    Structure:
      vrchat_package/
        gaussians.ply          (for VRChatGaussianSplatting)
        mesh.obj + mesh.mtl + albedo.png   (mesh/both mode)
        collision.obj          (if physics generated)
        metadata.json
        README.md
        unity_setup.md
    """
    cfg.ensure_dirs()
    pkg_dir = cfg.package_dir
    wants_mesh = cfg.mode in ("mesh", "both")

    # The package is entirely derived, so rebuild it rather than layering this run's
    # output over the last one's -- otherwise a `splat` run still ships the mesh.obj a
    # previous `both` run left behind, contradicting its own metadata.
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True)

    ply_src = cfg.output_dir / "gaussians.ply"
    has_splat = ply_src.exists()
    if has_splat:
        shutil.copy2(ply_src, pkg_dir / "gaussians.ply")
        log.info("Copied gaussians.ply to package")

    # Only ship the mesh if this run was actually asked for one -- a stale mesh.obj
    # from a previous `both` run must not leak into a `splat` package.
    has_mesh = wants_mesh and (cfg.mesh_dir / "mesh.obj").exists()
    if has_mesh:
        for name in MESH_FILES:
            src = cfg.mesh_dir / name
            if src.exists():
                shutil.copy2(src, pkg_dir / name)
        log.info("Copied mesh.obj (+ material and texture) to package")

    collision_src = cfg.mesh_dir / "collision.obj"
    has_physics = wants_mesh and collision_src.exists()
    if has_physics:
        shutil.copy2(collision_src, pkg_dir / "collision.obj")
        log.info("Copied collision.obj to package")

    gaussians = count_gaussians(pkg_dir / "gaussians.ply") if has_splat else 0
    geometry = _measure_mesh(pkg_dir / "mesh.obj") if has_mesh else None
    report = report_world_asset(
        triangles=geometry["triangles"] if geometry else 0,
        gaussians=gaussians,
        file_bytes={
            p.name: p.stat().st_size for p in sorted(pkg_dir.iterdir()) if p.is_file()
        },
        platform=Platform(cfg.platform),
    )
    for warning in report.warnings:
        log.warning("VRChat: %s", warning)
    log.info(
        "World asset: %d triangles, %d Gaussians, %.1fMB on disk",
        report.triangles, report.gaussians, report.total_mb,
    )

    metadata = {
        "name": "SplatCraft Export",
        "version": "0.1.0",
        "mode": cfg.mode,
        "platform": cfg.platform,
        "has_mesh": has_mesh,
        "has_physics": has_physics,
        "world": {
            "triangles": report.triangles,
            "gaussians": report.gaussians,
            "files": report.file_bytes,
            "total_mb": round(report.total_mb, 1),
            "warnings": report.warnings,
            # Said plainly, because the old metadata's confident "passes": true was a
            # number this code was in no position to produce.
            "download_size": "not knowable here -- read it off the VRChat SDK build panel",
        },
    }
    if geometry:
        metadata["transform"] = geometry["transform"]

    (pkg_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _write_readme(pkg_dir, cfg, metadata, report)
    _write_unity_setup(pkg_dir, cfg, geometry)

    log.info("VRChat package created at %s", pkg_dir)
    return pkg_dir


def _measure_mesh(mesh_path: Path) -> dict | None:
    """Triangle count and the bounds a human needs to place this thing in Unity."""
    import trimesh

    try:
        mesh = trimesh.load(str(mesh_path), force="mesh")
    except Exception as e:
        log.warning("Could not measure the mesh: %s", e)
        return None

    low, high = mesh.bounds
    return {
        "triangles": len(mesh.faces),
        "transform": {
            # nerfstudio's world, which ns-export stamps into the .ply header as
            # "Vertical Axis: z". Unity is Y-up and left-handed, so *something* has to
            # convert -- see unity_setup.md.
            "up_axis": "z",
            "bbox_min": [round(v, 4) for v in low.tolist()],
            "bbox_max": [round(v, 4) for v in high.tolist()],
            "extent": [round(v, 4) for v in (high - low).tolist()],
            # COLMAP reconstructs only up to an arbitrary similarity, and nerfstudio
            # rescales on top of that. These units are not metres and there is nothing in
            # the capture that says what they are.
            "units": "arbitrary (not metres) -- scale by eye against a 1.6m avatar",
        },
    }


def _write_readme(
    pkg_dir: Path, cfg: SplatCraftConfig, metadata: dict, report: WorldAssetReport
) -> None:
    lines = ["# SplatCraft VRChat Package", "", "## Contents"]
    if report.gaussians:
        lines.append(
            f"- `gaussians.ply` - 3D Gaussian Splatting data "
            f"({report.gaussians:,} Gaussians)"
        )
    if metadata["has_mesh"]:
        lines += [
            "- `mesh.obj` - surface mesh",
            "- `mesh.mtl` + `albedo.png` - its material and baked colour "
            "(**all three must stay together**)",
        ]
    if metadata["has_physics"]:
        lines.append("- `collision.obj` - convex hulls, one `o hull_N` group each")
    lines.append("- `unity_setup.md` - how to get this into Unity")

    lines += [
        "",
        "## Numbers",
        "",
        f"- Mode: {cfg.mode}, platform: {cfg.platform}",
        f"- Triangles: {report.triangles:,}",
        f"- Gaussians: {report.gaussians:,}",
        f"- On disk: {report.total_mb:.1f}MB",
        "",
        "There is no VRChat performance *rank* for a world -- that system is for avatars, "
        "and an earlier version of this file wrongly quoted it. The number that decides "
        "whether this uploads is the download size in the **VRChat SDK build panel**, "
        "which only Unity can tell you.",
    ]

    if report.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {w}" for w in report.warnings]

    (pkg_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_unity_setup(
    pkg_dir: Path, cfg: SplatCraftConfig, geometry: dict | None
) -> None:
    lines = [
        "# Unity Setup Guide",
        "",
        "Unity **2022.3.22f1** (the version VRChat requires) with the VRChat Worlds SDK.",
        "",
        "## Gaussian splat",
        "",
        "Install [VRChatGaussianSplatting](https://github.com/MichaelMoroz/VRChatGaussianSplatting)",
        "-- grab the `.unitypackage` from its Releases page and "
        "`Assets -> Import Package -> Custom Package`.",
        "",
        "Then, and this is *not* a component you add by hand:",
        "",
        "1. Menu: `Gaussian Splatting -> Import PLY Splats...`",
        "2. Add `gaussians.ply`, pick an output folder",
        "3. Options worth knowing:",
        "   - **sRGB colour correction** - costs two extra grab passes and needs an HDR",
        "     camera target, but without it the colours are wrong",
        "   - **SH band** - memory scales with this. Lower it first if the splat is heavy.",
        "   - **Multi-pass rendering** - splits a large splat into chunks; this is the",
        "     lever for VR framerate",
        "4. Import, then drag the generated **prefab** into the scene. The renderer and its",
        "   control UI are created for you.",
        "",
        "## Mesh",
        "",
        "1. Drop `mesh.obj`, `mesh.mtl` and `albedo.png` into `Assets/` **together** -- the",
        "   .obj references the other two by name, and Unity wires up the material on import.",
        "2. Drag the mesh into the scene.",
    ]

    if cfg.mode in ("mesh", "both"):
        lines += [
            "",
            "## Collider -- use the mesh, not collision.obj",
            "",
            "For a static world, put a **MeshCollider on `mesh.obj`** and leave Convex",
            "unticked. VRChat allows non-convex MeshColliders on world geometry, and that",
            "gives you a collider that matches what you see, exactly.",
            "",
            "`collision.obj` carries CoACD's convex decomposition as 32-ish `o hull_N`",
            "groups, and it is currently of no use to you: **Unity merges `o` groups on",
            "import** (it splits on material, not on object), so you get one concave lump",
            "rather than one collider per hull -- measured in 2022.3.22f1, not assumed. The",
            "decomposition only earns its keep on things that move or get picked up, and",
            "getting it into Unity would mean one .obj per hull, or an .fbx/.glb.",
        ]

    lines += [
        "",
        "## Orientation and scale -- read this before you wonder why it looks wrong",
        "",
        "The splat and the mesh both come out of nerfstudio's world, which is **Z-up**.",
        "Unity is Y-up and left-handed, and its OBJ importer does **not** convert: the mesh",
        "lands on its back (measured in 2022.3.22f1). Rotate it upright -- X = -90 -- or",
        "bake the rotation in before import.",
        "",
        "Do **not** assume the splat lands the same way. It comes in through a completely",
        "different importer, which does its own axis handling. **Align the mesh to the",
        "splat**, whichever way the splat ends up facing -- if they disagree, your collider",
        "does not match what the player sees.",
        "",
        "The units are not metres. COLMAP reconstructs only up to an arbitrary scale and",
        "nerfstudio rescales again on top, so nothing in the capture pins it down. Scale by",
        "eye against an avatar (~1.6m).",
    ]

    if geometry:
        extent = geometry["transform"]["extent"]
        lines += [
            "",
            f"For reference, the mesh spans `{extent[0]} x {extent[1]} x {extent[2]}` "
            "units in its own frame.",
        ]

    lines += ["", "Test in a private world before publishing."]

    (pkg_dir / "unity_setup.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
