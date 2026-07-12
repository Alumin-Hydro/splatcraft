"""SplatCraft pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class SplatCraftConfig:
    """Master config for the entire pipeline."""

    # === I/O ===
    # A directory of photos, or a single video file -- see utils.video.is_video.
    input_dir: Path
    output_dir: Path = field(default_factory=lambda: Path("output"))

    # === Pipeline mode ===
    mode: Literal["splat", "mesh", "both"] = "both"

    # === Preprocess (COLMAP) ===
    colmap_binary: str = "colmap"  # or full path
    camera_model: Literal["OPENCV", "SIMPLE_PINHOLE", "PINHOLE"] = "OPENCV"
    # Frames to pull out of a video input. More frames means more overlap for COLMAP, but
    # matching is exhaustive and therefore quadratic -- 150 frames is 11k pairs, 300 is 45k.
    video_frames: int = 150

    # === Train (3DGS) ===
    # Training runs as an `ns-train splatfacto` subprocess; only the knobs we actually
    # forward on the command line belong here.
    iterations: int = 30_000
    sh_degree: int = 3

    # === Export ===
    export_ply: bool = True

    # === Extract (mesh via Poisson reconstruction) ===
    target_face_count: int = 30_000
    # Gaussians fainter than this contribute noise, not surface. Applied to the
    # sigmoid of the stored opacity logit.
    mesh_opacity_threshold: float = 0.1
    # Poisson octree depth. Higher = finer detail and a much bigger mesh.
    poisson_depth: int = 9

    # === Physics (CoACD) ===
    coacd_threshold: float = 0.05
    max_convex_hulls: int = 32
    # CoACD takes minutes on a Poisson-derived mesh and offers no knob to bound it, so
    # bound it from outside. On expiry we fall back to a convex hull.
    coacd_timeout_s: int = 300

    # === Package ===
    platform: Literal["pc", "quest"] = "pc"
    rank: Literal["excellent", "good", "medium", "poor"] = "good"

    # === Runtime ===
    device: str = "cuda"
    verbose: bool = False

    @property
    def work_dir(self) -> Path:
        return self.output_dir / ".splatcraft_work"

    @property
    def colmap_dir(self) -> Path:
        return self.work_dir / "colmap"

    @property
    def frames_dir(self) -> Path:
        """Where frames extracted from a video input land. Empty for photo inputs."""
        return self.work_dir / "frames"

    @property
    def gaussians_dir(self) -> Path:
        return self.work_dir / "gaussians"

    @property
    def mesh_dir(self) -> Path:
        return self.work_dir / "mesh"

    @property
    def package_dir(self) -> Path:
        return self.output_dir / "vrchat_package"

    def ensure_dirs(self) -> None:
        for d in [
            self.output_dir,
            self.work_dir,
            self.colmap_dir,
            self.gaussians_dir,
            self.mesh_dir,
            self.package_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)
