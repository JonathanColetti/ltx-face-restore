"""Cut clean, license-checked face clips out of source videos.

For each source video:

1. License: its yt-dlp `<id>.info.json` must name a Creative Commons Attribution license
   (no NonCommercial, ShareAlike or NoDerivs), unless a license is given for the whole folder,
   such as your own recordings with signed releases.
2. Scene cuts split the video, so no clip spans a cut.
3. A face is detected on every `detect_every`-th frame. A window of `num_frames` frames is kept
   when every sampled frame has one dominant face, the face moves little, the square crop around
   it is at least `size` pixels (the target is never upscaled), and the face is sharp.
4. At most `max_clips_per_source` windows are kept per video, the sharpest first.

Output, in the output folder:

    clips/<source>_f<start>.mp4   square clean clips, input for `make-pairs`
    manifest.jsonl                provenance, crop and scores for every clip
    CREDITS.md                    attribution for every source video, as CC BY requires
"""

import json
import logging
import re
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from ltx_face_restore.faces import Box, FaceDetector
from ltx_face_restore.frames import Frame, scene_change, scene_thumbnail
from ltx_face_restore.video import VIDEO_SUFFIXES, iter_frames, video_fps, write_video

logger = logging.getLogger(__name__)

CC_BY = re.compile(r"creative commons attribution|\bcc[- ]by\b", re.IGNORECASE)
NOT_PERMISSIVE = re.compile(r"non-?commercial|share-?alike|no-?deriv|\bnc\b|\bsa\b|\bnd\b", re.IGNORECASE)


@dataclass(frozen=True)
class CurateConfig:
    size: int = 512
    num_frames: int = 49
    detect_every: int = 4
    crop_scale: float = 2.0
    min_sharpness: float = 60.0  # calibrated by eye on the pilot data; finalize_dataset.py uses the same
    max_motion: float = 0.1
    dominance: float = 0.25
    cut_threshold: float = 27.0
    max_clips_per_source: int = 3
    crf: int = 10


@dataclass(frozen=True)
class SourceInfo:
    id: str
    title: str
    uploader: str
    url: str
    license: str


@dataclass(frozen=True)
class Sample:
    face: Box | None
    sharpness: float


@dataclass(frozen=True)
class Window:
    start: int
    x: int
    y: int
    side: int
    face_side: float
    sharpness: float


def is_cc_by(license_text: str | None) -> bool:
    return (
        bool(license_text) and bool(CC_BY.search(license_text or "")) and not NOT_PERMISSIVE.search(license_text or "")
    )


def load_source_info(video: Path, license_override: str | None = None) -> SourceInfo | None:
    """Provenance from the yt-dlp sidecar. None when the license is not CC BY and no override is given."""
    sidecar = video.with_suffix(".info.json")
    info = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    license_text = license_override or info.get("license")
    if license_override is None and not is_cc_by(license_text):
        return None
    return SourceInfo(
        id=str(info.get("id", video.stem)),
        title=str(info.get("title", video.stem)),
        uploader=str(info.get("uploader") or info.get("channel") or "unknown"),
        url=str(info.get("webpage_url", "")),
        license=str(license_text),
    )


def face_sharpness(frame: Frame, box: Box) -> float:
    """Variance of the Laplacian of the face, resized to 256 px so faces of any size compare."""
    height, width = frame.shape[:2]
    x0, y0 = max(0, int(box.x)), max(0, int(box.y))
    x1, y1 = min(width, int(box.x + box.w)), min(height, int(box.y + box.h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dominant_face(faces: list[Box], dominance: float) -> Box | None:
    """The largest face, if every other face is under `dominance` times its area."""
    if not faces:
        return None
    ordered = sorted(faces, key=lambda b: b.area, reverse=True)
    if len(ordered) > 1 and ordered[1].area >= dominance * ordered[0].area:
        return None
    return ordered[0]


def scan(
    frames: Iterable[Frame],
    detector: FaceDetector,
    config: CurateConfig,
) -> tuple[dict[int, Sample], list[int], int, tuple[int, int]]:
    """One pass over a video: face samples, scene cut frames, frame count and (height, width)."""
    samples: dict[int, Sample] = {}
    cuts: list[int] = []
    previous: np.ndarray | None = None
    count, shape = 0, (0, 0)
    for index, frame in enumerate(frames):
        count, shape = index + 1, (frame.shape[0], frame.shape[1])
        thumb = scene_thumbnail(frame)
        if previous is not None and scene_change(previous, thumb) > config.cut_threshold:
            cuts.append(index)
        previous = thumb
        if index % config.detect_every == 0:
            face = dominant_face(detector.detect(frame), config.dominance)
            samples[index] = Sample(face, face_sharpness(frame, face) if face else 0.0)
    return samples, cuts, count, shape


def evaluate_window(
    start: int,
    samples: dict[int, Sample],
    shape: tuple[int, int],
    config: CurateConfig,
) -> Window | None:
    frames = range(start, start + config.num_frames)
    picked = [samples[f] for f in frames if f in samples]
    faces = [s.face for s in picked if s.face is not None]
    if not picked or len(faces) != len(picked):
        return None
    height, width = shape
    cx = statistics.median(b.center[0] for b in faces)
    cy = statistics.median(b.center[1] for b in faces)
    side = int(min(max(b.side for b in faces) * config.crop_scale, height, width)) // 2 * 2
    if side < config.size:
        return None
    if max(max(abs(b.center[0] - cx), abs(b.center[1] - cy)) for b in faces) > config.max_motion * side:
        return None
    sharpness = statistics.median(s.sharpness for s in picked)
    if sharpness < config.min_sharpness:
        return None
    x = int(min(max(cx - side / 2, 0), width - side))
    y = int(min(max(cy - side / 2, 0), height - side))
    return Window(start, x, y, side, float(statistics.median(b.side for b in faces)), float(sharpness))


def select_windows(
    samples: dict[int, Sample],
    cuts: list[int],
    count: int,
    shape: tuple[int, int],
    config: CurateConfig,
) -> list[Window]:
    """Non-overlapping windows inside single scenes, the sharpest `max_clips_per_source`, in time order."""
    step = config.detect_every
    windows: list[Window] = []
    bounds = [0, *cuts, count]
    for scene_start, scene_end in pairwise(bounds):
        start = -(-scene_start // step) * step
        while start + config.num_frames <= scene_end:
            window = evaluate_window(start, samples, shape, config)
            if window:
                windows.append(window)
                start = -(-(start + config.num_frames) // step) * step
            else:
                start += step
    best = sorted(windows, key=lambda w: w.sharpness, reverse=True)[: config.max_clips_per_source]
    return sorted(best, key=lambda w: w.start)


def extract_windows(
    video: Path, windows: list[Window], output_dir: Path, stem: str, config: CurateConfig
) -> list[Path]:
    fps = video_fps(video) or 25.0
    pending = iter(windows)
    current = next(pending, None)
    buffer: list[Frame] = []
    written: list[Path] = []
    for index, frame in enumerate(iter_frames(video)):
        if current is None:
            break
        if index < current.start:
            continue
        crop = frame[current.y : current.y + current.side, current.x : current.x + current.side]
        buffer.append(np.asarray(cv2.resize(crop, (config.size, config.size), interpolation=cv2.INTER_AREA)))
        if len(buffer) == config.num_frames:
            path = output_dir / f"{stem}_f{current.start}.mp4"
            write_video(path, buffer, fps, crf=config.crf)
            written.append(path)
            buffer, current = [], next(pending, None)
    return written


def write_credits(path: Path, sources: list[SourceInfo]) -> None:
    lines = [
        "# Credits",
        "",
        "Clips in this dataset were cut, cropped, resized and re-encoded from the videos below.",
        "",
    ]
    for source in sorted(sources, key=lambda s: s.id):
        title = source.title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        link = f"[{title}]({source.url})" if source.url else source.title
        lines.append(f"- {link} by {source.uploader}, {source.license}")
    path.write_text("\n".join(lines) + "\n")


def curate_video(
    video: Path,
    output_dir: Path,
    detector: FaceDetector,
    config: CurateConfig,
    license_override: str | None = None,
) -> tuple[SourceInfo | None, list[dict[str, object]]]:
    """Clips from one video, written to `output_dir/clips`. Returns the source and one manifest row per clip."""
    source = load_source_info(video, license_override)
    if source is None:
        logger.warning("%s: skipped, license is not CC BY", video.name)
        return None, []
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    samples, cuts, count, shape = scan(iter_frames(video), detector, config)
    windows = select_windows(samples, cuts, count, shape, config)
    paths = extract_windows(video, windows, clips_dir, video.stem, config)
    rows: list[dict[str, object]] = [
        {"clip": str(path.relative_to(output_dir)), "source": asdict(source), **asdict(window)}
        for window, path in zip(windows, paths, strict=True)
    ]
    logger.info("%s: %d clips from %d frames, %d scene cuts", video.name, len(rows), count, len(cuts))
    return source, rows


def curate(
    sources_dir: Path,
    output_dir: Path,
    detector: FaceDetector,
    config: CurateConfig,
    license_override: str | None = None,
) -> int:
    """Write the clips, manifest and credits described in the module docstring. Returns the clip count."""
    videos = sorted(p for p in sources_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        raise FileNotFoundError(f"no videos found in {sources_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    credited: list[SourceInfo] = []
    total = 0
    with (output_dir / "manifest.jsonl").open("w") as manifest:
        for video in videos:
            source, rows = curate_video(video, output_dir, detector, config, license_override)
            for row in rows:
                manifest.write(json.dumps(row) + "\n")
            if source and rows:
                credited.append(source)
            total += len(rows)
    write_credits(output_dir / "CREDITS.md", credited)
    return total
