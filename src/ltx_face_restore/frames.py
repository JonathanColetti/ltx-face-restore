"""Frame type and shaping helpers: square cropping and fixed-length windows."""

from collections.abc import Iterable, Iterator

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


def check_frame(frame: Frame) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected a uint8 HxWx3 frame, got {frame.dtype} {frame.shape}")


def to_square(frame: Frame, size: int) -> Frame:
    """Center-crop to a square and resize to `size` x `size`."""
    check_frame(frame)
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    crop = frame[top : top + side, left : left + side]
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return np.asarray(cv2.resize(crop, (size, size), interpolation=interpolation), dtype=np.uint8)


def windows(frames: Iterable[Frame], length: int) -> Iterator[list[Frame]]:
    """Consecutive, non-overlapping runs of `length` frames. A shorter tail is dropped."""
    if length < 1:
        raise ValueError(f"window length must be positive, got {length}")
    window: list[Frame] = []
    for frame in frames:
        window.append(frame)
        if len(window) == length:
            yield window
            window = []


def scene_thumbnail(frame: Frame) -> npt.NDArray[np.float32]:
    """A 64x36 HSV copy of a frame. Consecutive thumbnails that differ a lot mark a scene cut."""
    thumb = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    return thumb.astype(np.float32)


def scene_change(previous: npt.NDArray[np.float32], current: npt.NDArray[np.float32]) -> float:
    """Mean absolute difference of two scene thumbnails. Above about 27 is a hard cut."""
    return float(np.abs(current - previous).mean())
