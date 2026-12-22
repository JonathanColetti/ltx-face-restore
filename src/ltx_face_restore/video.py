"""Reading clips (video files or folders of frames) and writing H.264 through ffmpeg."""

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from ltx_face_restore.frames import Frame

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def is_clip(path: Path) -> bool:
    """A video file, or a folder holding image frames (the layout of the VFHQ zips)."""
    if path.is_file():
        return path.suffix.lower() in VIDEO_SUFFIXES
    return path.is_dir() and any(p.suffix.lower() in IMAGE_SUFFIXES for p in path.iterdir())


def find_clips(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if is_clip(p))


def video_fps(path: Path) -> float | None:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) if capture.isOpened() else 0.0
    finally:
        capture.release()
    return fps or None


def iter_frames(path: Path) -> Iterator[Frame]:
    """Yield uint8 HxWx3 BGR frames from a video file or a folder of frames in name order."""
    if path.is_dir():
        for image in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"cannot read image {image}")
            yield np.asarray(frame, dtype=np.uint8)
        return

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"cannot open video {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield np.asarray(frame, dtype=np.uint8)
    finally:
        capture.release()


def write_video(path: Path, frames: Iterable[Frame], fps: float, crf: int = 18) -> None:
    """Encode BGR frames as H.264 yuv420p. For reference clips the CRF is part of the degradation."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to write videos")
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("no frames to write")
    height, width = first.shape[:2]
    if height % 2 or width % 2:
        raise ValueError(f"yuv420p needs even dimensions, got {width}x{height}")

    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(path),
    ]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdin is not None
        assert process.stderr is not None
        try:
            for frame in (first, *frames):
                if frame.shape[:2] != (height, width):
                    raise ValueError("all frames must share one size")
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            pass  # ffmpeg exited early; its stderr is reported below
        finally:
            process.stdin.close()
        stderr = process.stderr.read().decode(errors="replace")
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.strip()}")
