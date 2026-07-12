"""Stage 1: Preprocess — run COLMAP SfM to get camera poses + sparse points.

COLMAP itself is invoked directly (feature extraction -> matching -> mapper), but the
COLMAP -> transforms.json conversion is delegated to nerfstudio's `colmap_to_json`.
That converter handles the quaternion math, the world-to-camera inversion, the
OpenCV -> OpenGL axis flip and every COLMAP camera model correctly, and it also emits
the sparse point cloud that splatfacto uses to initialize the Gaussians.

Note we deliberately do NOT shell out to `ns-process-data`: it pipes every image through
ffmpeg even with `--num-downscales 0`, which would make ffmpeg a hard requirement for a
job that is otherwise a plain file copy.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.colmap import COLMAP_HINT, colmap_env, find_colmap
from splatcraft.utils.proc import run_streaming

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_IMAGES = 3


def _collect_images(input_dir: Path, exclude: Path | None = None) -> list[Path]:
    """Find input images recursively, in stable order.

    `exclude` keeps the walk out of the pipeline's own output directory. It matters when
    the output lands inside the input tree (`splatcraft build .`): the frames we stage
    into the COLMAP workspace are themselves images under `input_dir`, and a second run
    would otherwise re-ingest them as new photos -- handing COLMAP a pile of zero-baseline
    duplicate views.
    """
    skip = exclude.resolve() if exclude is not None else None

    images = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if skip is not None and skip in p.resolve().parents:
            continue
        images.append(p)

    if not images:
        raise FileNotFoundError(
            f"No images found in {input_dir} "
            f"(looked recursively for {', '.join(sorted(IMAGE_EXTS))})"
        )
    if len(images) < MIN_IMAGES:
        raise ValueError(
            f"Only {len(images)} image(s) in {input_dir}; need at least {MIN_IMAGES} "
            f"for structure-from-motion to have a chance."
        )
    return images


def _input_fingerprint(images: list[Path], input_dir: Path, camera_model: str) -> str:
    """Identify the photo set a COLMAP workspace was built from.

    Keyed on relative path + size + mtime rather than content: re-hashing gigabytes of
    JPEG on every run costs more than it saves, and the two failure directions are not
    symmetric. A false miss just re-runs COLMAP -- slow, still correct. A false hit would
    train on the wrong scene and say nothing.
    """
    h = hashlib.sha256()
    h.update(camera_model.encode())
    for img in images:
        st = img.stat()
        rel = img.relative_to(input_dir).as_posix()
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
    return h.hexdigest()


def _reset_workspace(colmap_dir: Path) -> None:
    """Clear every COLMAP artifact that describes the previous photo set."""
    shutil.rmtree(colmap_dir / "images", ignore_errors=True)
    shutil.rmtree(colmap_dir / "sparse", ignore_errors=True)
    (colmap_dir / "database.db").unlink(missing_ok=True)
    (colmap_dir / "transforms.json").unlink(missing_ok=True)
    (colmap_dir / "sparse_pc.ply").unlink(missing_ok=True)


def _stage_images(src_images: list[Path], images_dir: Path) -> None:
    """Copy input images into the COLMAP workspace, de-duplicating basenames."""
    log.info("Copying %d images to %s", len(src_images), images_dir)
    seen: set[str] = set()
    for i, img in enumerate(src_images):
        name = img.name
        if name in seen:
            # Nested input dirs can repeat a basename; keep both.
            name = f"{img.stem}_{i:04d}{img.suffix}"
        seen.add(name)
        dst = images_dir / name
        if not dst.exists():
            shutil.copy2(img, dst)


def run_colmap(cfg: SplatCraftConfig) -> Path:
    """Run COLMAP SfM and convert the result to nerfstudio's transforms.json.

    Returns the COLMAP output directory, containing:
      - images/                 (copied input frames)
      - sparse/0/*.bin          (COLMAP reconstruction)
      - transforms.json         (nerfstudio format)
      - sparse_pc.ply           (point cloud, used to seed splatfacto)
    """
    cfg.ensure_dirs()

    transforms_path = cfg.colmap_dir / "transforms.json"
    images_dir = cfg.colmap_dir / "images"
    sparse_dir = cfg.colmap_dir / "sparse"
    recon_dir = sparse_dir / "0"
    db_path = cfg.colmap_dir / "database.db"
    stamp_path = cfg.colmap_dir / "input.stamp"

    src_images = _collect_images(cfg.input_dir, exclude=cfg.output_dir)
    fingerprint = _input_fingerprint(src_images, cfg.input_dir, cfg.camera_model)
    staged = stamp_path.read_text(encoding="utf-8").strip() if stamp_path.exists() else None

    if staged == fingerprint and transforms_path.exists():
        log.info("COLMAP output for these photos already exists, skipping")
        return cfg.colmap_dir

    if staged != fingerprint:
        # Whatever is in this workspace was built from a different photo set (or from
        # before we started stamping it, in which case we can't tell). The staged frames,
        # the feature database and the reconstruction all describe those other photos,
        # and COLMAP would happily build on top of them rather than replace them.
        if staged is not None:
            log.info("Input photos changed since the last run; rebuilding COLMAP workspace")
        _reset_workspace(cfg.colmap_dir)
    # Otherwise the fingerprint matches but transforms.json is missing: an earlier run
    # died during conversion. Keep the workspace and pick up where it left off.

    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    _stage_images(src_images, images_dir)

    # COLMAP's GPU SIFT needs an OpenGL context, which headless boxes don't have.
    use_gpu = "1" if cfg.device.startswith("cuda") else "0"

    reconstruction_done = (
        (recon_dir / "cameras.bin").exists()
        and (recon_dir / "images.bin").exists()
        and (recon_dir / "points3D.bin").exists()
    )
    if reconstruction_done:
        # Reconstruction survived from an earlier run that died during conversion.
        # Reuse it -- but still fall through to the conversion below, which is the
        # step that actually produces transforms.json.
        log.info("Reusing existing COLMAP reconstruction at %s", recon_dir)
    else:
        colmap = find_colmap(cfg.colmap_binary)
        env = colmap_env(colmap)

        def _run(cmd: list[str]) -> None:
            run_streaming(cmd, not_found_hint=COLMAP_HINT, env=env)

        log.info("Step 1/4: Feature extraction")
        _run([
            colmap, "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(images_dir),
            "--ImageReader.camera_model", cfg.camera_model,
            "--ImageReader.single_camera", "1",
            "--SiftExtraction.use_gpu", use_gpu,
        ])

        log.info("Step 2/4: Feature matching")
        _run([
            colmap, "exhaustive_matcher",
            "--database_path", str(db_path),
            "--SiftMatching.use_gpu", use_gpu,
        ])

        log.info("Step 3/4: Sparse reconstruction (mapper)")
        _run([
            colmap, "mapper",
            "--database_path", str(db_path),
            "--image_path", str(images_dir),
            "--output_path", str(sparse_dir),
        ])

        if not (recon_dir / "images.bin").exists():
            raise RuntimeError(
                "COLMAP mapper produced no reconstruction. The photos likely don't "
                "overlap enough, or are too blurry/low-texture to match."
            )

    log.info("Step 4/4: Converting to transforms.json")
    from nerfstudio.process_data.colmap_utils import colmap_to_json

    num_registered = colmap_to_json(recon_dir=recon_dir, output_dir=cfg.colmap_dir)

    if num_registered == 0:
        raise RuntimeError("COLMAP registered 0 images; nothing to train on.")

    if num_registered < MIN_IMAGES:
        raise RuntimeError(
            f"COLMAP registered only {num_registered} of {len(src_images)} images. "
            f"Structure-from-motion needs at least {MIN_IMAGES} registered views to "
            f"produce usable poses -- the photos likely don't overlap enough."
        )

    if num_registered < len(src_images):
        # Not fatal, but everything downstream is reconstructed from the registered
        # views alone. Saying only "3 images registered" reads like success; the number
        # that matters is how many were thrown away.
        log.warning(
            "COLMAP registered only %d of %d images -- the other %d were dropped. "
            "The splat and mesh will be built from those %d views alone, so expect "
            "weak geometry. More overlap between shots is the fix.",
            num_registered,
            len(src_images),
            len(src_images) - num_registered,
            num_registered,
        )
    else:
        log.info("COLMAP done: all %d images registered", num_registered)

    stamp_path.write_text(fingerprint, encoding="utf-8")
    return cfg.colmap_dir
