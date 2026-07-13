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

    # === Extract (mesh via TSDF fusion of rendered depth) ===
    target_face_count: int = 30_000
    # Voxels across the scene's depth. Rendered depth is noisy, and a fine grid faithfully
    # reconstructs that noise: at 512 this scene fused to 14M triangles, and decimating
    # that far down to the budget shatters the mesh. Aim to come out of fusion within ~10x
    # of the target so decimation is a trim, not a demolition.
    tsdf_resolution: int = 256
    # A pixel the Gaussians barely cover is sky, or the fuzzy halo around a silhouette --
    # not surface. Splatfacto reports coverage as `accumulation`; below this, the pixel
    # carries no depth.
    tsdf_min_accumulation: float = 0.98
    # Colour is baked from one sample per vertex, so past a point more texels only
    # interpolate the same data more finely. 1024 already gives ~35 texels per triangle
    # at the default face count; going higher grows the upload for no detail.
    texture_resolution: int = 1024

    # === Physics (CoACD) ===
    coacd_threshold: float = 0.05
    max_convex_hulls: int = 32
    # CoACD takes minutes on a Poisson-derived mesh and offers no knob to bound it, so
    # bound it from outside. On expiry we fall back to a convex hull.
    coacd_timeout_s: int = 300

    # === Package ===
    # There is deliberately no `rank` here. VRChat's performance ranks are an *avatar*
    # system; this pipeline builds a world, which VRChat does not rank. The knob drove
    # nothing geometric and existed only to stamp a reassuring, meaningless label into
    # metadata.json. See utils/vrchat.py.
    platform: Literal["pc", "quest"] = "pc"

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
    def nerfstudio_dir(self) -> Path:
        """ns-train's output root: checkpoints and config.yml. Stage 4 renders the model,
        so it needs these, not just the exported .ply."""
        return self.output_dir / "nerfstudio_output"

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
