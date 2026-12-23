import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ltx_face_restore.faces import Box
from ltx_face_restore.frames import Frame
from ltx_face_restore.video import write_video


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "ffmpeg: needs the ffmpeg and ffprobe binaries on PATH")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if not missing:
        return
    if os.environ.get("CI"):
        # On a laptop the ffmpeg tests are skipped. In CI that would hide them, so fail instead.
        raise pytest.UsageError(f"CI is set but {' and '.join(missing)} is not on PATH")
    if missing:
        skip = pytest.mark.skip(reason=f"needs {' and '.join(missing)}")
        for item in items:
            if "ffmpeg" in item.keywords:
                item.add_marker(skip)


def _textured_frame(seed: int = 0, height: int = 64, width: int = 64) -> Frame:
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


@pytest.fixture
def textured_frame() -> Callable[..., Frame]:
    """Random pixels: fine detail that blur and downscaling visibly remove."""
    return _textured_frame


@pytest.fixture
def make_clip() -> Callable[..., Path]:
    def make(path: Path, num_frames: int, height: int = 72, width: int = 96) -> Path:
        write_video(path, [_textured_frame(i, height, width) for i in range(num_frames)], fps=25.0)
        return path

    return make


class FixedDetector:
    """A face detector that finds the same faces in every frame, and none in an empty one."""

    def __init__(self, faces: list[Box]) -> None:
        self.faces = faces

    def detect(self, frame: Frame) -> list[Box]:
        return list(self.faces) if frame.size else []


@pytest.fixture
def fixed_detector() -> Callable[[list[Box]], FixedDetector]:
    return FixedDetector
