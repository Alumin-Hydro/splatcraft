"""Stage 3: Export — publish the trained .ply as the pipeline's top-level artifact."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.splat_ply import validate_gaussian_ply

log = logging.getLogger(__name__)


def export_ply(cfg: SplatCraftConfig) -> Path:
    """Copy the trained Gaussians to output_dir/gaussians.ply.

    nerfstudio's splatfacto already writes the standard 3DGS .ply layout, which is what
    the VRChat splat renderers read -- so this is a copy, not a conversion. What it adds
    is the check that the file really is a splat before we ship it.
    """
    cfg.ensure_dirs()

    src_ply = cfg.gaussians_dir / "gaussians.ply"
    if not src_ply.exists():
        raise FileNotFoundError(
            f"No trained Gaussians at {src_ply}. Did the training stage complete?"
        )

    num_gaussians = validate_gaussian_ply(src_ply)

    dst_ply = cfg.output_dir / "gaussians.ply"
    if src_ply.resolve() != dst_ply.resolve():
        shutil.copy2(src_ply, dst_ply)

    size_mb = dst_ply.stat().st_size / (1024 * 1024)
    log.info("Exported %s (%d Gaussians, %.1f MB)", dst_ply, num_gaussians, size_mb)
    return dst_ply
