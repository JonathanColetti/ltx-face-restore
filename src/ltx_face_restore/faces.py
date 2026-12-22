"""Face detection with OpenCV's YuNet (MIT licensed model from opencv_zoo)."""

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ltx_face_restore.frames import Frame

logger = logging.getLogger(__name__)

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
    "face_detection_yunet_2026may.onnx"
)
YUNET_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def side(self) -> float:
        return max(self.w, self.h)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


class FaceDetector(Protocol):
    def detect(self, frame: Frame) -> list[Box]: ...


class YuNetDetector:
    """Frames are downscaled before detection: YuNet finds faces of about 10 to 300 pixels."""

    def __init__(self, model: Path, score_threshold: float = 0.8, max_side: int = 640) -> None:
        self._net = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score_threshold)
        self._max_side = max_side

    def detect(self, frame: Frame) -> list[Box]:
        height, width = frame.shape[:2]
        scale = min(1.0, self._max_side / max(height, width))
        small = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self._net.setInputSize((small.shape[1], small.shape[0]))
        faces: np.ndarray | None = self._net.detect(small)[1]
        if faces is None:
            return []
        rows = np.asarray(faces, dtype=np.float64)
        return [Box(x=r[0] / scale, y=r[1] / scale, w=r[2] / scale, h=r[3] / scale, score=r[14]) for r in rows.tolist()]


def default_model_path() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "ltx-face-restore" / "face_detection_yunet_2026may.onnx"


def ensure_yunet_model(path: Path | None = None) -> Path:
    """Download the YuNet model once, checking its SHA-256."""
    path = path or default_model_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading YuNet face detector to %s", path)
    with urllib.request.urlopen(YUNET_URL, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != YUNET_SHA256:
        raise RuntimeError(f"YuNet model checksum mismatch: {digest}")
    path.write_bytes(data)
    return path
