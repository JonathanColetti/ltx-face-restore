"""Clip-level quality scores used to filter curated clips."""

from collections.abc import Iterable

import cv2
import numpy as np

from ltx_face_restore.frames import Frame


def _gray(frame: Frame, size: int) -> Frame:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def nonrigid_motion(frames: Iterable[Frame], gap: int = 4, size: int = 256) -> float:
    """How much the centre of the clip moves beyond a rigid shift, rotation and zoom.

    Each frame is aligned to the one `gap` frames later with a similarity transform fitted to tracked
    corners. A talking face leaves residual motion around the mouth and eyes; a still photo, panned or
    zoomed as in a slideshow, aligns almost perfectly and scores near zero. Returns the median over frame
    pairs of the 95th percentile absolute residual in the central half, in 8-bit grey levels.
    """
    grays = [_gray(f, size) for f in frames]
    lo, hi = size // 4, size - size // 4
    scores: list[float] = []
    for first, second in zip(grays[:-gap:gap], grays[gap::gap], strict=False):
        corners = cv2.goodFeaturesToTrack(first, 300, 0.01, 5)
        if corners is None or len(corners) < 10:
            continue
        moved, status, _ = cv2.calcOpticalFlowPyrLK(first, second, corners, None)
        tracked = status.ravel() == 1
        if tracked.sum() < 10:
            continue
        transform, _ = cv2.estimateAffinePartial2D(
            corners[tracked], moved[tracked], method=cv2.RANSAC, ransacReprojThreshold=1.0
        )
        if transform is None:
            continue
        aligned = cv2.warpAffine(first, transform, (size, size), borderMode=cv2.BORDER_REFLECT)
        residual = np.abs(aligned.astype(np.float32) - second.astype(np.float32))[lo:hi, lo:hi]
        scores.append(float(np.percentile(residual, 95)))
    return float(np.median(scores)) if scores else 0.0
