"""Load a trained nerfstudio model and render its training views.

Stage 4 needs the model as a *renderer*, not as a bag of Gaussians -- see stages/extract.py
for why. This is the seam where we borrow nerfstudio's rasterizer to do that.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RenderedView:
    """One training view, rendered by the trained model.

    `depth` is z-depth in the model's world units, already zeroed wherever nothing was
    actually rendered. `w2c` is world-to-camera in OpenCV convention (X right, Y down,
    +Z forward), which is what Open3D and OpenCV both want.
    """

    rgb: np.ndarray         # (H, W, 3) uint8
    depth: np.ndarray       # (H, W) float32, 0 = no measurement
    intrinsics: np.ndarray  # (3, 3)
    w2c: np.ndarray         # (4, 4)
    width: int
    height: int


def find_train_config(nerfstudio_dir: Path) -> Path | None:
    """Find the config.yml ns-train wrote, newest first."""
    configs = sorted(
        nerfstudio_dir.rglob("config.yml"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return configs[0] if configs else None


class TrainedModel:
    """A trained splatfacto model, held open so its views can be rendered more than once.

    Loading is the expensive part -- the checkpoint runs to hundreds of megabytes -- so the
    caller gets to iterate the views repeatedly (size the voxel grid, then fuse) off a
    single load.
    """

    def __init__(self, config_yml: Path, min_accumulation: float) -> None:
        import torch
        from nerfstudio.utils.eval_utils import eval_setup

        self._torch = torch
        self._min_accumulation = min_accumulation

        _, pipeline, _, step = eval_setup(config_yml, test_mode="inference")
        self._model = pipeline.model
        self._cameras = pipeline.datamanager.train_dataset.cameras
        log.info("Loaded trained model from step %s (%d views)", step, len(self._cameras))

    def __len__(self) -> int:
        return len(self._cameras)

    def views(self, stride: int = 1) -> Iterator[RenderedView]:
        """Render the training views, `stride`-subsampled. Lazy: 150 views at 720x1280
        held at once would be gigabytes."""
        cameras = self._cameras
        device = self._model.device

        for i in range(0, len(cameras), stride):
            camera = cameras[i : i + 1].to(device)
            with self._torch.no_grad():
                out = self._model.get_outputs_for_camera(camera)

            rgb = out["rgb"].detach().cpu().numpy()
            depth = out["depth"].detach().cpu().numpy().squeeze(-1)
            # Splatfacto fills depth with its own maximum wherever alpha is zero -- the
            # sky, or anywhere the Gaussians simply don't reach. That is not a surface, and
            # fusing it would wrap the scene in a shell at max range. Open3D reads 0 as "no
            # measurement", so say so.
            acc = out["accumulation"].detach().cpu().numpy().squeeze(-1)
            depth = np.where(acc >= self._min_accumulation, depth, 0.0).astype(np.float32)

            k = cameras.get_intrinsics_matrices()[i].numpy().astype(np.float64)

            # nerfstudio stores camera-to-world in OpenGL convention: X right, Y up, camera
            # looks down -Z. Open3D and OpenCV want X right, Y down, +Z forward. Negating
            # the camera frame's Y and Z columns converts between them; getting this wrong
            # turns the mesh inside out and mirrors it.
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :4] = cameras.camera_to_worlds[i].numpy().astype(np.float64)
            c2w[:3, 1:3] *= -1

            yield RenderedView(
                rgb=(np.clip(rgb, 0, 1) * 255).astype(np.uint8),
                depth=depth,
                intrinsics=k,
                w2c=np.linalg.inv(c2w),
                width=int(cameras.width[i].item()),
                height=int(cameras.height[i].item()),
            )
