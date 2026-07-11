"""Stage 6: Package — bundle everything into a VRChat-ready package."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.splat_ply import count_gaussians
from splatcraft.utils.vrchat import (
    PerformanceRank,
    Platform,
    ValidationResult,
    validate_for_vrchat,
)

log = logging.getLogger(__name__)


def package_vrchat(cfg: SplatCraftConfig) -> Path:
    """Create a VRChat package directory with all assets.

    Structure:
      vrchat_package/
        gaussians.ply          (for VRChatGaussianSplatting)
        mesh.obj               (mesh/both mode)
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
    mesh_src = cfg.mesh_dir / "mesh.obj"
    has_mesh = wants_mesh and mesh_src.exists()
    if has_mesh:
        shutil.copy2(mesh_src, pkg_dir / "mesh.obj")
        log.info("Copied mesh.obj to package")

    collision_src = cfg.mesh_dir / "collision.obj"
    has_physics = wants_mesh and collision_src.exists()
    if has_physics:
        shutil.copy2(collision_src, pkg_dir / "collision.obj")
        log.info("Copied collision.obj to package")

    validation = _validate_mesh(pkg_dir / "mesh.obj", cfg) if has_mesh else None

    metadata = {
        "name": "SplatCraft Export",
        "version": "0.1.0",
        "mode": cfg.mode,
        "platform": cfg.platform,
        "rank": cfg.rank,
        "num_gaussians": count_gaussians(pkg_dir / "gaussians.ply") if has_splat else 0,
        "has_mesh": has_mesh,
        "has_physics": has_physics,
    }
    if validation is not None:
        metadata["vrchat"] = {
            "triangles": validation.triangles,
            "actual_rank": validation.rank.value,
            "passes": validation.passes,
            "issues": validation.issues,
        }
    (pkg_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    _write_readme(pkg_dir, cfg, metadata, validation)
    _write_unity_setup(pkg_dir, cfg)

    log.info("VRChat package created at %s", pkg_dir)
    return pkg_dir


def _validate_mesh(mesh_path: Path, cfg: SplatCraftConfig) -> ValidationResult | None:
    """Check the packaged mesh against VRChat's performance limits."""
    import trimesh

    try:
        mesh = trimesh.load(str(mesh_path), force="mesh")
    except Exception as e:
        log.warning("Could not measure mesh for VRChat validation: %s", e)
        return None

    result = validate_for_vrchat(
        triangles=len(mesh.faces),
        materials=1,
        bones=0,
        platform=Platform(cfg.platform),
        target_rank=PerformanceRank(cfg.rank),
    )

    if result.passes:
        log.info(
            "VRChat check: %d triangles, rank %s (target %s/%s) OK",
            result.triangles, result.rank.value, cfg.platform, cfg.rank,
        )
    else:
        for issue in result.issues:
            log.warning("VRChat check: %s", issue)
        log.warning("Mesh ranks as %s, below the %s target", result.rank.value, cfg.rank)

    return result


def _write_readme(
    pkg_dir: Path,
    cfg: SplatCraftConfig,
    metadata: dict,
    validation: ValidationResult | None,
) -> None:
    lines = [
        "# SplatCraft VRChat Package",
        "",
        "## Contents",
    ]
    if metadata["num_gaussians"]:
        lines.append(
            f"- `gaussians.ply` - 3D Gaussian Splatting data "
            f"({metadata['num_gaussians']:,} Gaussians)"
        )
    if metadata["has_mesh"]:
        lines.append("- `mesh.obj` - Extracted surface mesh")
    if metadata["has_physics"]:
        lines.append("- `collision.obj` - Convex collision body")
    lines.append("- `unity_setup.md` - Unity import steps")

    lines += [
        "",
        "## VRChat Setup (Splat)",
        "",
        "1. Install [VRChatGaussianSplatting]"
        "(https://github.com/MichaelMoroz/VRChatGaussianSplatting)",
        "2. Create a GameObject with the GaussianSplatRenderer component",
        "3. Assign `gaussians.ply` as the splat asset",
        "4. Position and scale as needed",
    ]

    if metadata["has_mesh"]:
        lines += [
            "",
            "## VRChat Setup (Mesh)",
            "",
            "1. Import `mesh.obj` into Unity",
            "2. Set up materials and textures",
        ]
        if metadata["has_physics"]:
            lines.append("3. Add a MeshCollider and assign `collision.obj`")
        lines.append("4. Upload via the VRChat SDK")

    lines += [
        "",
        "## Settings",
        f"- Mode: {cfg.mode}",
        f"- Platform: {cfg.platform}",
        f"- Quality target: {cfg.rank}",
    ]

    if validation is not None:
        status = "PASS" if validation.passes else "OVER BUDGET"
        lines += [
            "",
            "## Performance",
            f"- Triangles: {validation.triangles:,}",
            f"- VRChat rank: **{validation.rank.value}** ({status})",
        ]
        for issue in validation.issues:
            lines.append(f"- {issue}")

    (pkg_dir / "README.md").write_text("\n".join(lines) + "\n")


def _write_unity_setup(pkg_dir: Path, cfg: SplatCraftConfig) -> None:
    lines = [
        "# Unity Setup Guide",
        "",
        "## Gaussian Splatting",
        "",
        "```",
        "1. Open Unity 2022.3+ with the VRChat SDK3",
        "2. Import the VRChatGaussianSplatting package",
        "3. Create an empty GameObject",
        "4. Add Component -> GaussianSplatRenderer",
        '5. Set "File" to gaussians.ply',
        "6. Adjust scale/position in the scene",
        "7. Upload via the VRChat SDK",
        "```",
    ]

    if cfg.mode in ("mesh", "both"):
        lines += [
            "",
            "## Mesh",
            "",
            "```",
            "1. Import mesh.obj into Unity (Assets -> Import New Asset)",
            "2. Drag it into the scene",
            "3. Add a MeshCollider component",
            "4. Assign collision.obj as the collider mesh (if present)",
            "5. Assign a material/shader",
            "6. Upload via the VRChat SDK",
            "```",
        ]

    lines += [
        "",
        "## Notes",
        f"- Platform: {cfg.platform}",
        f"- Quality target: {cfg.rank}",
        "- Test in a private world before publishing",
    ]

    (pkg_dir / "unity_setup.md").write_text("\n".join(lines) + "\n")
