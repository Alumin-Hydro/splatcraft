"""SplatCraft pipeline — orchestrate all stages."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from splatcraft.config import SplatCraftConfig

log = logging.getLogger(__name__)


def run_pipeline(cfg: SplatCraftConfig) -> Path:
    """Run the full SplatCraft pipeline.

    Stages:
      1. Preprocess (COLMAP -> transforms.json) — skip if transforms.json exists
      2. Train (ns-train splatfacto, then ns-export -> gaussians.ply)
      3. Export (publish gaussians.ply)
      4. Extract mesh (Poisson; mesh/both mode)
      5. Physics (CoACD collider; mesh/both mode)
      6. Package (VRChat assets)

    Returns path to the output package directory.
    """
    start = time.time()
    log.info("=" * 60)
    log.info("SplatCraft Pipeline — mode=%s", cfg.mode)
    log.info("Input:  %s", cfg.input_dir)
    log.info("Output: %s", cfg.output_dir)
    log.info("=" * 60)

    cfg.ensure_dirs()

    # Stage 1: Preprocess
    # run_colmap decides for itself whether the existing workspace was built from these
    # photos; a guard here keyed only on transforms.json existing would skip that check
    # and reuse another scene's poses.
    log.info("[Stage 1] Running COLMAP preprocessing...")
    from splatcraft.stages.preprocess import run_colmap
    t = time.time()
    run_colmap(cfg)
    log.info("[Stage 1] Done in %.1fs", time.time() - t)

    # Stage 2: Train
    log.info("[Stage 2] Training 3D Gaussians...")
    from splatcraft.stages.train import train
    t = time.time()
    train(cfg)
    log.info("[Stage 2] Done in %.1fs", time.time() - t)

    # Stage 3: Export PLY
    if cfg.export_ply:
        log.info("[Stage 3] Exporting .ply...")
        from splatcraft.stages.export_splat import export_ply
        t = time.time()
        export_ply(cfg)
        log.info("[Stage 3] Done in %.1fs", time.time() - t)

    # Stage 4-5: Mesh + Physics (only for mesh/both modes)
    #
    # These are downgradeable. By the time we get here the expensive part -- training --
    # is done and the .ply is on disk, so a mesh failure should cost you the mesh, not
    # the run: we still want Stage 6 to package what did succeed. Stage 5 additionally
    # depends on Stage 4's output, so it only runs if a mesh actually came out.
    if cfg.mode in ("mesh", "both"):
        mesh_path = None
        log.info("[Stage 4] Extracting mesh...")
        from splatcraft.stages.extract import extract_mesh
        t = time.time()
        try:
            mesh_path = extract_mesh(cfg)
            log.info("[Stage 4] Done in %.1fs", time.time() - t)
        except Exception as e:
            log.warning("[Stage 4] Mesh extraction failed, packaging without it: %s", e)

        if mesh_path is None:
            log.warning("[Stage 5] Skipped (no mesh to build a collider from)")
        else:
            log.info("[Stage 5] Generating physics...")
            from splatcraft.stages.physics import generate_physics
            t = time.time()
            try:
                generate_physics(cfg)
                log.info("[Stage 5] Done in %.1fs", time.time() - t)
            except Exception as e:
                log.warning("[Stage 5] Physics failed, packaging without a collider: %s", e)
    else:
        log.info("[Stage 4-5] Skipped (splat mode)")

    # Stage 6: Package
    log.info("[Stage 6] Packaging VRChat assets...")
    from splatcraft.stages.package import package_vrchat
    t = time.time()
    pkg_dir = package_vrchat(cfg)
    log.info("[Stage 6] Done in %.1fs", time.time() - t)

    total = time.time() - start
    log.info("=" * 60)
    log.info("Pipeline complete in %.1fs", total)
    log.info("Output: %s", pkg_dir)
    log.info("=" * 60)

    return pkg_dir
