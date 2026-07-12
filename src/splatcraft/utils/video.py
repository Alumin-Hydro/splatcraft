"""Extract still frames from a video, preferring the sharp ones.

Goes through OpenCV rather than nerfstudio's `ns-process-data`, which pipes every frame
through ffmpeg -- ffmpeg is not installed on the target machines and this is otherwise a
decode-and-write job.

Sampling is deliberately not uniform. Handheld video is full of motion blur, and a blurred
frame is worse than no frame: COLMAP finds no stable features in it, so the frame either
fails to register or registers against smeared features and drags the pose solution with
it. Instead we cut the video into as many windows as we want frames and keep the sharpest
frame in each -- uniform coverage in time, best available frame at every point along it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# Sharpness is measured on a half-size frame: the Laplacian variance of a downscaled frame
# still orders frames within one video correctly, and it halves the decode-side cost.
SHARPNESS_SCALE = 0.5

JPEG_QUALITY = 95


def is_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


def _sharpness(frame, cv2) -> float:
    """Variance of the Laplacian -- low means the frame is smeared."""
    small = cv2.resize(frame, None, fx=SHARPNESS_SCALE, fy=SHARPNESS_SCALE,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(video: Path, out_dir: Path, count: int) -> list[Path]:
    """Write `count` frames from `video` into `out_dir`, sharpest-per-window.

    Returns the frames written, in temporal order. Fewer than `count` come back if the
    video is shorter than that.
    """
    import cv2

    if count < 1:
        raise ValueError(f"Need at least 1 frame, asked for {count}")

    # Pass 1: score every frame. We keep the scores, not the frames -- holding a whole
    # video's worth of decoded frames would cost gigabytes.
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open {video}. OpenCV may lack a decoder for this container/codec."
        )
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    scores: list[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        scores.append(_sharpness(frame, cv2))
    cap.release()

    total = len(scores)
    if total == 0:
        raise RuntimeError(f"{video} decoded to 0 frames; the file may be truncated.")

    duration = total / fps if fps else 0.0
    log.info("Video: %d frames, %.1f fps, %.1fs", total, fps, duration)

    # Pass 2: sharpest frame from each of `count` equal windows.
    count = min(count, total)
    edges = np.linspace(0, total, count + 1).astype(int)
    picks = sorted({
        int(lo + np.argmax(scores[lo:hi]))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        if hi > lo
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    written: list[Path] = []
    wanted = set(picks)
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        if i not in wanted:
            continue
        path = out_dir / f"frame_{len(written):04d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            cap.release()
            raise RuntimeError(f"Failed to write {path}")
        written.append(path)
    cap.release()

    # Whether picking on sharpness actually bought anything is worth saying out loud: if
    # the whole video is smeared, the ratio sits at ~1 and no amount of frames will help.
    picked = np.asarray([scores[i] for i in picks])
    everything = np.asarray(scores)
    log.info(
        "Extracted %d frames to %s (sharpest of each %d-frame window)",
        len(written), out_dir, max(1, total // count),
    )
    log.info(
        "Sharpness: median %.0f vs %.0f across the whole video (%.2fx); "
        "worst kept frame %.0f, worst frame in the video %.0f",
        np.median(picked), np.median(everything),
        np.median(picked) / max(np.median(everything), 1e-9),
        picked.min(), everything.min(),
    )
    return written
