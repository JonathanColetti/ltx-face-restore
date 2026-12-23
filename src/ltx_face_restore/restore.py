"""Restore the faces in a whole video: find them, crop them like the training clips, restore and paste them back.

1. Scan: one pass finds scene cuts and every face box. Only the boxes are kept.
2. Track: in each shot, every face is followed from frame to frame by overlap. A face is restored when it is
   found in at least `min_coverage` of the shot's frames and its crop is at least `min_face_ratio` of the
   largest one's, up to `max_faces` faces, largest first. Each box is smoothed over time, so the crop moves
   like a slow camera instead of jittering. Shots with no such face are left as they are.
3. Crop: a square of `crop_scale` times the face size, kept inside the frame and resized to `size`. This is
   the same framing `curate` used for the training clips: one face per crop, as the LoRA was trained.
4. Restore: each face separately, in windows of `window` frames that overlap by `overlap` frames, crossfaded
   where they overlap. A shot shorter than one window is padded by playing it backwards, and the padding is
   dropped afterwards. Time grows with the number of faces.
5. Paste: each restored crop is resized back and blended in with a feathered square mask. Where the crops of two
   faces overlap, each pixel goes to the face whose center is nearer (relative to face size), with a soft seam,
   so one face's crop never paints over the other face. The original audio is copied over.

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
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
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
    max_faces: int = 4
    min_face_ratio: float = 0.4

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
        if self.max_faces < 1:
            raise ValueError(f"max_faces must be at least 1, got {self.max_faces}")
        if not 0 <= self.min_face_ratio <= 1:
            raise ValueError(f"min_face_ratio must be between 0 and 1, got {self.min_face_ratio}")


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    side: int
    # The face center, which differs from the crop center when the crop is pushed back inside the frame.
    center: tuple[float, float] | None = field(default=None, compare=False)

    @property
    def face_center(self) -> tuple[float, float]:
        return self.center if self.center is not None else (self.x + self.side / 2, self.y + self.side / 2)


@dataclass(frozen=True)
class Shot:
    start: int
    end: int
    faces: list[list[Crop]]  # per restored face, one crop per frame; empty when the shot is left as it is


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


def track_faces(detections: list[list[Box]], min_iou: float = 0.2) -> list[list[Box | None]]:
    """Every face followed through the frames: per face, its box in each frame, or None where it is not found.

    Each frame's boxes are matched to the faces' last boxes by overlap, best pairs first. A box that overlaps
    no face by `min_iou` starts a new face, and a face that is missed keeps its last box to match against later.
    """
    tracks: list[list[Box | None]] = []
    last: list[Box] = []
    for index, boxes in enumerate(detections):
        pairs = sorted(
            ((iou(last[t], box), t, d) for t in range(len(tracks)) for d, box in enumerate(boxes)), reverse=True
        )
        matched: dict[int, int] = {}
        for score, t, d in pairs:
            if score < min_iou:
                break
            if t not in matched and d not in matched.values():
                matched[t] = d
        for t, tracked in enumerate(tracks):
            tracked.append(boxes[matched[t]] if t in matched else None)
            if t in matched:
                last[t] = boxes[matched[t]]
        for d, box in enumerate(boxes):
            if d not in matched.values():
                tracks.append([None] * index + [box])
                last.append(box)
    return tracks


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
        crops.append(Crop(x, y, side, center=(cx, cy)))
    return crops


def plan_shots(
    detections: list[list[Box]], cuts: list[int], shape: tuple[int, int], config: RestoreConfig
) -> list[Shot]:
    shots = []
    for start, end in pairwise([0, *cuts, len(detections)]):
        candidates: list[tuple[int, list[Crop]]] = []
        for tracked in track_faces(detections[start:end]):
            if sum(box is not None for box in tracked) / (end - start) < config.min_coverage:
                continue
            crops = crops_for(smooth_track(tracked, config.smooth_sigma), shape, config.crop_scale)
            median_side = int(np.median([c.side for c in crops]))
            if median_side >= config.min_side:
                candidates.append((median_side, crops))
        candidates.sort(key=lambda c: c[0], reverse=True)
        kept = [crops for side, crops in candidates if side >= config.min_face_ratio * candidates[0][0]]
        kept = kept[: config.max_faces]
        if kept:
            logger.info("frames %d to %d: %d face(s) to restore", start, end - 1, len(kept))
        else:
            logger.info("frames %d to %d: no face big enough in enough frames, left as is", start, end - 1)
        shots.append(Shot(start, end, kept))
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


def blend_windows(
    crops: Sequence[Frame] | npt.NDArray[np.uint8], restorer: Restorer, window: int, overlap: int
) -> Iterator[Frame]:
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
        chunk = list(crops[start : start + window])  # crops may be an array kept on disk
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


def overlaps(a: Crop, b: Crop) -> bool:
    return a.x < b.x + b.side and b.x < a.x + a.side and a.y < b.y + b.side and b.y < a.y + a.side


def ownership(crop: Crop, others: list[Crop], seam: float) -> npt.NDArray[np.float32]:
    """Side x side x 1 weights: 1 where this crop's face is the nearest face, easing to 0 where another face is.

    Distances are divided by each crop's side, so a big face keeps the pixels around it from a small face next
    to it. The seam is `seam` of a side wide.
    """
    ys, xs = np.mgrid[crop.y : crop.y + crop.side, crop.x : crop.x + crop.side].astype(np.float32) + 0.5

    def distance(other: Crop) -> npt.NDArray[np.float32]:
        cx, cy = other.face_center
        return np.asarray(np.hypot(xs - cx, ys - cy) / other.side, dtype=np.float32)

    own = distance(crop)
    weight = np.ones((crop.side, crop.side), np.float32)
    for other in others:
        margin = distance(other) - own  # above 0 where this face is nearer
        weight = np.minimum(weight, np.clip(0.5 + margin / max(seam, 1e-6), 0, 1))
    return weight[..., None]


def paste_all(frame: Frame, faces: list[tuple[Frame, Crop, npt.NDArray[np.float32]]]) -> Frame:
    """Blend restored faces into `frame`, each resized to its crop with its mask.

    Where masks add up to more than 1 the faces are averaged by weight, and the frame shows through where they
    add up to less.
    """
    height, width = frame.shape[:2]
    total = np.zeros((height, width, 3), np.float32)
    weight = np.zeros((height, width, 1), np.float32)
    for face, crop, mask in faces:
        interpolation = cv2.INTER_AREA if crop.side < face.shape[0] else cv2.INTER_CUBIC
        resized = cv2.resize(face, (crop.side, crop.side), interpolation=interpolation).astype(np.float32)
        region = (slice(crop.y, crop.y + crop.side), slice(crop.x, crop.x + crop.side))
        total[region] += mask * resized
        weight[region] += mask
    blended = (total + np.maximum(0.0, 1 - weight) * frame.astype(np.float32)) / np.maximum(weight, 1.0)
    return np.asarray(np.clip(blended.round(), 0, 255), dtype=np.uint8)


def paste(frame: Frame, face: Frame, crop: Crop, mask: npt.NDArray[np.float32]) -> Frame:
    return paste_all(frame, [(face, crop, mask)])


def pick_scale(shots: list[Shot], shape: tuple[int, int], config: RestoreConfig) -> float:
    """The output scale: as asked, or enough to bring the median face crop up to `size`, within the limits."""
    sides = [c.side for s in shots for crops in s.faces for c in crops]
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
    cx, cy = crop.face_center
    return Crop(x, y, side, center=(cx * scale, cy * scale))


def draw_crops(frame: Frame, crops: list[Crop]) -> Frame:
    out = frame.copy()
    for crop in crops:
        thickness = max(2, crop.side // 100)
        corner = (crop.x + crop.side - 1, crop.y + crop.side - 1)
        cv2.rectangle(out, (crop.x, crop.y), corner, (0, 255, 0), thickness)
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
    with_faces = [s for s in shots if s.faces]
    tracks = sum(len(s.faces) for s in with_faces)
    logger.info(
        "%d frames, %d shots, %d with faces to restore (%d face tracks)",
        len(detections), len(shots), len(with_faces), tracks,
    )  # fmt: skip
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

    # Rows of the restored array, in the order restore_crops writes them: shot, then face, then frame.
    rows: dict[int, list[tuple[Crop, int]]] = {}
    row = 0
    for shot in with_faces:
        for crops in shot.faces:
            for i, crop in enumerate(crops):
                rows.setdefault(shot.start + i, []).append((crop, row))
                row += 1

    with tempfile.TemporaryDirectory() as tmp:
        restored: np.ndarray | None = None
        if restorer is not None and with_faces:
            restored = restore_crops(source, shots, restorer, config, Path(tmp))

        def frames_out() -> Iterator[Frame]:
            for index, frame in enumerate(iter_frames(source)):
                big = enlarge(frame)
                here = rows.get(index)
                if not here:
                    yield big
                    continue
                targets = [scale_crop(crop, scale, (big.shape[0], big.shape[1])) for crop, _ in here]
                if restored is None:
                    yield draw_crops(big, targets)
                    continue
                faces = []
                for k, (target, (_, face_row)) in enumerate(zip(targets, here, strict=True)):
                    mask = mask_cache.setdefault(target.side, feather_mask(target.side, config.feather))
                    others = [o for j, o in enumerate(targets) if j != k and overlaps(o, target)]
                    if others:
                        mask = mask * ownership(target, others, config.feather)
                    faces.append((np.asarray(restored[face_row], dtype=np.uint8), target, mask))
                yield paste_all(big, faces)

        video_only = Path(tmp) / "video.mp4"
        write_video(video_only, frames_out(), fps, crf=config.crf)
        output.parent.mkdir(parents=True, exist_ok=True)
        copy_audio(video_only, source, output)
    return shots


def restore_crops(source: Path, shots: list[Shot], restorer: Restorer, config: RestoreConfig, tmp: Path) -> np.ndarray:
    """Restored crops of every face in every frame, ordered by shot, then face, then frame.

    Both the restored crops and each shot's input crops are kept on disk in `tmp`, so long videos fit in memory.
    """
    total = sum((s.end - s.start) * len(s.faces) for s in shots)
    size = config.size
    out = np.lib.format.open_memmap(tmp / "restored.npy", mode="w+", dtype=np.uint8, shape=(total, size, size, 3))
    frames = iter_frames(source)
    position, row = 0, 0
    for shot in shots:
        for _ in range(shot.start - position):
            next(frames)
        position = shot.end
        length = shot.end - shot.start
        if not shot.faces:
            for _ in range(length):
                next(frames)
            continue
        shape = (len(shot.faces), length, size, size, 3)
        crops = np.lib.format.open_memmap(tmp / "crops.npy", mode="w+", dtype=np.uint8, shape=shape)
        for i in range(length):
            frame = next(frames)
            for f, face_crops in enumerate(shot.faces):
                crops[f, i] = cut_crop(frame, face_crops[i], size)
        for f in range(len(shot.faces)):
            logger.info("restoring frames %d to %d, face %d of %d", shot.start, shot.end - 1, f + 1, len(shot.faces))
            for restored in blend_windows(crops[f], restorer, config.window, config.overlap):
                out[row] = restored
                row += 1
        del crops
    out.flush()
    return out
