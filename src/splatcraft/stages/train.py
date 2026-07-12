"""Stage 2: Train — wrap nerfstudio's ns-train splatfacto, then export the .ply.

ns-train on its own produces a checkpoint and a config.yml, never a .ply. Getting the
Gaussians out is a second command, `ns-export gaussian-splat`, which loads the config
and writes splat.ply.
"""

from __future__ import annotations

import logging
from pathlib import Path

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.nerfstudio import find_train_config
from splatcraft.utils.proc import find_executable, run_streaming

log = logging.getLogger(__name__)

NERFSTUDIO_HINT = "Install nerfstudio: pip install nerfstudio"


def _find_ns(name: str) -> str:
    try:
        return find_executable(name)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{name} not found. {NERFSTUDIO_HINT}") from e


def train(cfg: SplatCraftConfig) -> Path:
    """Train 3D Gaussians with splatfacto and export them to a .ply.

    Expects COLMAP output at cfg.colmap_dir (transforms.json + images/).
    Returns the path to the exported gaussians.ply.
    """
    cfg.ensure_dirs()

    transforms = cfg.colmap_dir / "transforms.json"
    if not transforms.exists():
        raise FileNotFoundError(f"transforms.json not found at {transforms}")

    images_dir = cfg.colmap_dir / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"images/ not found at {images_dir}")

    log.info("Training splatfacto: %d iterations, SH degree %d", cfg.iterations, cfg.sh_degree)
    run_streaming(
        [
            _find_ns("ns-train"), "splatfacto",
            "--data", str(cfg.colmap_dir),
            "--output-dir", str(cfg.nerfstudio_dir),
            "--max-num-iterations", str(cfg.iterations),
            "--pipeline.model.sh-degree", str(cfg.sh_degree),
            "--viewer.quit-on-train-completion", "True",
        ],
        not_found_hint=NERFSTUDIO_HINT,
    )

    config_yml = find_train_config(cfg.nerfstudio_dir)
    if config_yml is None:
        raise RuntimeError(
            f"ns-train exited cleanly but wrote no config.yml under {cfg.nerfstudio_dir}. "
            f"Nothing to export."
        )
    log.info("Trained model config: %s", config_yml)

    # ns-train never emits a .ply -- this is the step that actually produces one.
    log.info("Exporting Gaussians to .ply")
    run_streaming(
        [
            _find_ns("ns-export"), "gaussian-splat",
            "--load-config", str(config_yml),
            "--output-dir", str(cfg.gaussians_dir),
        ],
        not_found_hint=NERFSTUDIO_HINT,
    )

    splat_ply = cfg.gaussians_dir / "splat.ply"
    if not splat_ply.exists():
        raise RuntimeError(
            f"ns-export gaussian-splat produced no splat.ply in {cfg.gaussians_dir}"
        )

    gaussians_ply = cfg.gaussians_dir / "gaussians.ply"
    splat_ply.replace(gaussians_ply)

    size_mb = gaussians_ply.stat().st_size / (1024 * 1024)
    log.info("Training complete: %s (%.1f MB)", gaussians_ply, size_mb)
    return gaussians_ply
