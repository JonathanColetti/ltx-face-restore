"""Synthetic, temporally consistent degradation of face clips.

One parameter set is drawn per clip and applied to every frame, so the damage stays
consistent over time like real footage. Only sensor noise is redrawn per frame. The
H.264 step happens when the clip is written, see `ltx_face_restore.video.write_video`.
"""

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ltx_face_restore.frames import Frame, check_frame

UPSCALE_INTERPOLATIONS = {
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


@dataclass(frozen=True)
class DegradationRanges:
    """Inclusive ranges that per-clip parameters are drawn from. Noise is on the 0-255 scale."""

    blur_sigma: tuple[float, float] = (0.2, 3.0)
    downscale: tuple[float, float] = (1.0, 4.0)
    noise_sigma: tuple[float, float] = (0.0, 12.0)
    jpeg_quality: tuple[int, int] = (30, 95)
    crf: tuple[int, int] = (18, 38)


@dataclass(frozen=True)
class DegradationParams:
    blur_sigma: float
    downscale: float
    upscale_interpolation: str
    noise_sigma: float
    jpeg_quality: int
    crf: int

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def sample_params(rng: np.random.Generator, ranges: DegradationRanges | None = None) -> DegradationParams:
    r = ranges or DegradationRanges()
    return DegradationParams(
        blur_sigma=float(rng.uniform(*r.blur_sigma)),
        downscale=float(rng.uniform(*r.downscale)),
        upscale_interpolation=str(rng.choice(list(UPSCALE_INTERPOLATIONS))),
        noise_sigma=float(rng.uniform(*r.noise_sigma)),
        jpeg_quality=int(rng.integers(r.jpeg_quality[0], r.jpeg_quality[1] + 1)),
        crf=int(rng.integers(r.crf[0], r.crf[1] + 1)),
    )


def degrade_frame(frame: Frame, params: DegradationParams, rng: np.random.Generator) -> Frame:
    """Blur, downscale and upscale back, add noise, then JPEG compress. The size is kept."""
    check_frame(frame)
    height, width = frame.shape[:2]
    out = frame

    if params.blur_sigma > 0:
        out = np.asarray(cv2.GaussianBlur(out, (0, 0), params.blur_sigma), dtype=np.uint8)

    if params.downscale > 1:
        small = (max(1, round(width / params.downscale)), max(1, round(height / params.downscale)))
        out = np.asarray(cv2.resize(out, small, interpolation=cv2.INTER_AREA), dtype=np.uint8)
        upscale = UPSCALE_INTERPOLATIONS[params.upscale_interpolation]
        out = np.asarray(cv2.resize(out, (width, height), interpolation=upscale), dtype=np.uint8)

    if params.noise_sigma > 0:
        noise = rng.normal(0.0, params.noise_sigma, out.shape)
        out = np.clip(np.rint(out + noise), 0, 255).astype(np.uint8)

    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.asarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR), dtype=np.uint8)


def degrade_frames(
    frames: Iterable[Frame],
    params: DegradationParams,
    rng: np.random.Generator,
) -> Iterator[Frame]:
    for frame in frames:
        yield degrade_frame(frame, params, rng)
