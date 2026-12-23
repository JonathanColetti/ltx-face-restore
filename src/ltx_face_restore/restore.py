"""Restore the face in a whole video: find it, crop it like the training clips, restore and paste it back.

1. Scan: one pass finds scene cuts and every face box. Only the boxes are kept.
2. Track: in each shot, follow the face that is largest when it first appears. Shots where it is found in
   fewer than `min_coverage` of the frames are left as they are. The box is smoothed over time, so the crop
   moves like a slow camera instead of jittering.
3. Crop: a square of `crop_scale` times the face size, kept inside the frame and resized to `size`. This is
   the same framing `curate` used for the training clips.
4. Restore: windows of `window` frames that overlap by `overlap` frames, crossfaded where they overlap. A
   shot shorter than one window is padded by playing it backwards, and the padding is dropped afterwards.
5. Paste: each restored crop is resized back and blended in with a feathered square mask. The original
   audio is copied over.

With `scale` above 1 the output is larger than the input. The face is restored at `size` pixels as always and
pasted back at the larger size, so less of its new detail is lost; the rest of the frame is enlarged with Lanczos
resizing. `scale=None` picks the factor that brings the median face crop up to `size`, at most `max_scale`, with
the output no larger than `max_output_side` either way.

The model sits behind `Restorer`, a function from `window` crops to `window` restored crops, so everything
else here runs and is tested without a GPU.
"""

import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from ltx_face_restore.faces import Box, FaceDetector
from ltx_face_restore.frames import Frame, scene_change, scene_thumbnail
from ltx_face_restore.video import iter_frames, video_fps, write_video

logger = logging.getLogger(__name__)

Restorer = Callable[[list[Frame]], list[Frame]]


@dataclass(frozen=True)
class RestoreConfig:
    size: int = 512
    window: int = 49
    overlap: int = 8
    crop_scale: float = 2.0
    smooth_sigma: float = 6.0
    min_coverage: float = 0.5
    min_side: int = 64
    feather: float = 0.12
    cut_threshold: float = 27.0
    crf: int = 16
    scale: float | None = 1.0  # None picks it from the face size
    max_scale: float = 4.0
    max_output_side: int = 3840

    def __post_init__(self) -> None:
        if self.size % 32:
            raise ValueError(f"LTX needs sizes divisible by 32, got {self.size}")
        if self.window % 8 != 1:
            raise ValueError(f"LTX needs windows of 8k + 1 frames, got {self.window}")
        if not 0 <= self.overlap < self.window:
            raise ValueError(f"overlap must be at least 0 and below the window of {self.window}, got {self.overlap}")
        if self.crop_scale <= 0:
            raise ValueError(f"crop_scale must be above 0, got {self.crop_scale}")
        if self.scale is not None and self.scale <= 0:
            raise ValueError(f"scale must be above 0, or None for auto, got {self.scale}")
        if self.max_scale < 1:
            raise ValueError(f"max_scale must be at least 1, got {self.max_scale}")


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    side: int


@dataclass(frozen=True)
class Shot:
    start: int
    end: int
    crops: list[Crop] | None  # one per frame, or None when the shot is left as it is


def scan(
    frames: Iterable[Frame], detector: FaceDetector, cut_threshold: float
) -> tuple[list[list[Box]], list[int], tuple[int, int]]:
    """Face boxes for every frame, the frames that start a new scene, and the frame (height, width)."""
    detections: list[list[Box]] = []
    cuts: list[int] = []
    previous: npt.NDArray[np.float32] | None = None
    shape = (0, 0)
    for index, frame in enumerate(frames):
        shape = (frame.shape[0], frame.shape[1])
        current = scene_thumbnail(frame)
        if previous is not None and scene_change(previous, current) > cut_threshold:
            cuts.append(index)
        previous = current
        detections.append(detector.detect(frame))
    return detections, cuts, shape


def iou(a: Box, b: Box) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def track(detections: list[list[Box]], min_iou: float = 0.2) -> list[Box | None]:
    """Follow the largest face of the first frame that has one, matching each frame by overlap."""
    tracked: list[Box | None] = []
    last: Box | None = None
    for boxes in detections:
        if last is None:
            pick = max(boxes, key=lambda b: b.area) if boxes else None
        else:
            anchor = last
            best = max(boxes, key=lambda b: iou(b, anchor), default=None)
            pick = best if best is not None and iou(best, anchor) >= min_iou else None
        tracked.append(pick)
        last = pick or last
    return tracked


def gaussian_smooth(values: npt.NDArray[np.float64], sigma: float) -> npt.NDArray[np.float64]:
    if sigma <= 0 or len(values) < 2:
        return values
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def smooth_track(tracked: list[Box | None], sigma: float) -> npt.NDArray[np.float64]:
    """Center x, center y and side for every frame: gaps filled by interpolation, then smoothed."""
    found = [i for i, box in enumerate(tracked) if box is not None]
    if not found:
        raise ValueError("no face in this shot")
    frames = np.arange(len(tracked))
    columns = []
    for key in range(3):
        known = [(b.center[0], b.center[1], b.side)[key] for b in tracked if b is not None]
        filled = np.interp(frames, found, known)
        columns.append(gaussian_smooth(filled, sigma))
    return np.stack(columns, axis=1)


def crops_for(track_values: npt.NDArray[np.float64], shape: tuple[int, int], crop_scale: float) -> list[Crop]:
    height, width = shape
    crops = []
    for cx, cy, face_side in track_values.tolist():
        side = int(min(face_side * crop_scale, height, width)) // 2 * 2
        x = round(min(max(cx - side / 2, 0), width - side))
        y = round(min(max(cy - side / 2, 0), height - side))
        crops.append(Crop(x, y, side))
    return crops


def plan_shots(
    detections: list[list[Box]], cuts: list[int], shape: tuple[int, int], config: RestoreConfig
) -> list[Shot]:
    shots = []
    for start, end in pairwise([0, *cuts, len(detections)]):
        tracked = track(detections[start:end])
        coverage = sum(box is not None for box in tracked) / (end - start)
        if coverage < config.min_coverage:
            logger.info("frames %d to %d: face found in %.0f%% of frames, left as is", start, end - 1, coverage * 100)
            shots.append(Shot(start, end, None))
            continue
        crops = crops_for(smooth_track(tracked, config.smooth_sigma), shape, config.crop_scale)
        median_side = int(np.median([c.side for c in crops]))
        if median_side < config.min_side:
            logger.info("frames %d to %d: face crop of %d px is too small, left as is", start, end - 1, median_side)
            shots.append(Shot(start, end, None))
            continue
        shots.append(Shot(start, end, crops))
    return shots


def plan_windows(length: int, window: int, overlap: int) -> list[int]:
    """Start frames of windows that cover `length` frames, consecutive windows sharing `overlap` frames."""
    if not 0 <= overlap < window:
        raise ValueError(f"overlap must be at least 0 and less than the window, got {overlap}")
    if length <= window:
        return [0]
    starts = list(range(0, length - window, window - overlap))
    return [*starts, length - window]


def pad_window(frames: list[Frame], length: int) -> list[Frame]:
    """Pad a short run of frames to `length` by playing it backwards and forwards again."""
    if not frames:
        raise ValueError("no frames to pad")
    if len(frames) == 1:
        return frames * length
    cycle = frames + frames[-2:0:-1]
    return [cycle[i % len(cycle)] for i in range(length)]


def blend_windows(crops: list[Frame], restorer: Restorer, window: int, overlap: int) -> Iterator[Frame]:
    """Restore `crops` in overlapping windows and yield one frame per crop.

    Where windows overlap, frames are a weighted average: each window fades in over its first `overlap` frames
    and out over its last, except at the ends of the shot.
    """
    count = len(crops)
    starts = plan_windows(count, window, overlap)
    total: dict[int, npt.NDArray[np.float32]] = {}
    weights: dict[int, float] = {}
    emitted = 0
    for k, start in enumerate(starts):
        chunk = crops[start : start + window]
        restored = restorer(pad_window(chunk, window))[: len(chunk)]
        if len(restored) != len(chunk):
            raise ValueError(f"restorer returned {len(restored)} frames for {len(chunk)}")
        for i, frame in enumerate(restored):
            weight = 1.0
            if start > 0:
                weight = min(weight, (i + 1) / (overlap + 1))
            if start + len(chunk) < count:
                weight = min(weight, (len(chunk) - i) / (overlap + 1))
            index = start + i
            total[index] = total.get(index, np.zeros(frame.shape, np.float32)) + weight * frame.astype(np.float32)
            weights[index] = weights.get(index, 0.0) + weight
        done = starts[k + 1] if k + 1 < len(starts) else count
        while emitted < done:
            mean = total.pop(emitted) / weights.pop(emitted)
            yield np.clip(mean.round(), 0, 255).astype(np.uint8)
            emitted += 1


def feather_mask(side: int, feather: float) -> npt.NDArray[np.float32]:
    """1 in the middle, easing to 0 at the edges over `feather` of the side, as side x side x 1."""
    ramp_width = max(1, int(side * feather))
    edge = np.minimum(np.arange(side), np.arange(side)[::-1]).astype(np.float32)
    ramp = np.clip((edge + 0.5) / ramp_width, 0, 1)
    ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
    return np.outer(ramp, ramp)[..., None].astype(np.float32)


def cut_crop(frame: Frame, crop: Crop, size: int) -> Frame:
    patch = frame[crop.y : crop.y + crop.side, crop.x : crop.x + crop.side]
    interpolation = cv2.INTER_AREA if crop.side > size else cv2.INTER_CUBIC
    return np.asarray(cv2.resize(patch, (size, size), interpolation=interpolation), dtype=np.uint8)


def paste(frame: Frame, face: Frame, crop: Crop, mask: npt.NDArray[np.float32]) -> Frame:
    interpolation = cv2.INTER_AREA if crop.side < face.shape[0] else cv2.INTER_CUBIC
    resized = cv2.resize(face, (crop.side, crop.side), interpolation=interpolation).astype(np.float32)
    out = frame.copy()
    region = out[crop.y : crop.y + crop.side, crop.x : crop.x + crop.side].astype(np.float32)
    blended = mask * resized + (1 - mask) * region
    out[crop.y : crop.y + crop.side, crop.x : crop.x + crop.side] = np.clip(blended.round(), 0, 255).astype(np.uint8)
    return out


def pick_scale(shots: list[Shot], shape: tuple[int, int], config: RestoreConfig) -> float:
    """The output scale: as asked, or enough to bring the median face crop up to `size`, within the limits."""
    sides = [c.side for s in shots for c in s.crops or []]
    if config.scale is not None:
        wanted = config.scale
    elif sides:
        wanted = min(max(config.size / float(np.median(sides)), 1.0), config.max_scale)
    else:
        wanted = 1.0
    limit = config.max_output_side / max(shape)
    if wanted > limit:
        logger.warning("scale %.2f would exceed %d px, using %.2f", wanted, config.max_output_side, limit)
    return min(wanted, limit)


def output_size(shape: tuple[int, int], scale: float) -> tuple[int, int]:
    """(height, width) of the output, even for yuv420p."""
    height, width = shape
    return int(height * scale) // 2 * 2, int(width * scale) // 2 * 2


def scale_crop(crop: Crop, scale: float, size: tuple[int, int]) -> Crop:
    """The crop in output pixels, kept inside a frame of `size` (height, width)."""
    height, width = size
    side = min(int(crop.side * scale) // 2 * 2, height, width)
    x = min(round(crop.x * scale), width - side)
    y = min(round(crop.y * scale), height - side)
    return Crop(x, y, side)


def draw_crop(frame: Frame, crop: Crop) -> Frame:
    out = frame.copy()
    thickness = max(2, crop.side // 100)
    cv2.rectangle(out, (crop.x, crop.y), (crop.x + crop.side - 1, crop.y + crop.side - 1), (0, 255, 0), thickness)
    return out


def even_size(frame: Frame) -> Frame:
    """yuv420p needs even dimensions: drop a last row or column when needed."""
    height, width = frame.shape[:2]
    return frame[: height // 2 * 2, : width // 2 * 2]


def copy_audio(video_only: Path, source: Path, output: Path) -> None:
    """Mux the restored video with the source audio, if it has any."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to write videos")
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-shortest", str(output),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")


def restore_video(
    source: Path,
    output: Path,
    detector: FaceDetector,
    restorer: Restorer | None,
    config: RestoreConfig,
) -> list[Shot]:
    """Write `output` with every face shot restored. With `restorer=None` the crops are drawn instead."""
    detections, cuts, shape = scan(iter_frames(source), detector, config.cut_threshold)
    if not detections:
        raise ValueError(f"no frames read from {source}")
    shots = plan_shots(detections, cuts, shape, config)
    faces = [s for s in shots if s.crops is not None]
    logger.info("%d frames, %d shots, %d with a face to restore", len(detections), len(shots), len(faces))
    fps = video_fps(source) or 25.0
    mask_cache: dict[int, npt.NDArray[np.float32]] = {}
    scale = pick_scale(shots, shape, config)
    out_size = output_size(shape, scale) if scale != 1.0 else shape
    if scale != 1.0:
        logger.info("output scaled by %.2f to %dx%d", scale, out_size[1], out_size[0])

    def enlarge(frame: Frame) -> Frame:
        if scale == 1.0:
            return even_size(frame)
        resized = cv2.resize(frame, (out_size[1], out_size[0]), interpolation=cv2.INTER_LANCZOS4)
        return np.asarray(resized, dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        restored: np.ndarray | None = None
        if restorer is not None and faces:
            restored = restore_crops(source, shots, restorer, config, Path(tmp) / "restored.npy")

        def frames_out() -> Iterator[Frame]:
            crop_of = {s.start + i: c for s in faces for i, c in enumerate(s.crops or [])}
            row_of = {frame: row for row, frame in enumerate(sorted(crop_of))}
            for index, frame in enumerate(iter_frames(source)):
                crop = crop_of.get(index)
                big = enlarge(frame)
                if crop is None:
                    yield big
                    continue
                target = scale_crop(crop, scale, (big.shape[0], big.shape[1]))
                if restored is None:
                    yield draw_crop(big, target)
                else:
                    mask = mask_cache.setdefault(target.side, feather_mask(target.side, config.feather))
                    yield paste(big, np.asarray(restored[row_of[index]], dtype=np.uint8), target, mask)

        video_only = Path(tmp) / "video.mp4"
        write_video(video_only, frames_out(), fps, crf=config.crf)
        output.parent.mkdir(parents=True, exist_ok=True)
        copy_audio(video_only, source, output)
    return shots


def restore_crops(
    source: Path, shots: list[Shot], restorer: Restorer, config: RestoreConfig, store: Path
) -> np.ndarray:
    """Restored crops for every face frame, in frame order, kept on disk so long videos fit in memory."""
    total = sum(s.end - s.start for s in shots if s.crops is not None)
    out = np.lib.format.open_memmap(store, mode="w+", dtype=np.uint8, shape=(total, config.size, config.size, 3))
    frames = iter_frames(source)
    position, row = 0, 0
    for shot in shots:
        for _ in range(shot.start - position):
            next(frames)
        position = shot.end
        if shot.crops is None:
            for _ in range(shot.end - shot.start):
                next(frames)
            continue
        crops = [cut_crop(next(frames), crop, config.size) for crop in shot.crops]
        logger.info("restoring frames %d to %d", shot.start, shot.end - 1)
        for frame in blend_windows(crops, restorer, config.window, config.overlap):
            out[row] = frame
            row += 1
    out.flush()
    return out
