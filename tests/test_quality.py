import cv2
import numpy as np

from ltx_face_restore.frames import Frame
from ltx_face_restore.quality import nonrigid_motion


def _photo(size: int = 256) -> Frame:
    """Smooth texture with trackable corners, like a photo rather than sensor noise."""
    noise = np.random.default_rng(0).integers(0, 256, (size, size, 3), dtype=np.uint8)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    return np.asarray(cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX), dtype=np.uint8)


def _shifted(frame: Frame, dx: float, scale: float) -> Frame:
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0.0, scale)
    matrix[0, 2] += dx
    return np.asarray(cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REFLECT), dtype=np.uint8)


def test_still_frames_score_zero() -> None:
    frame = _photo()
    assert nonrigid_motion([frame] * 17) == 0.0


def test_panned_photo_scores_low() -> None:
    frame = _photo()
    frames = [_shifted(frame, dx=0.5 * i, scale=1 + 0.002 * i) for i in range(17)]
    assert nonrigid_motion(frames) < 5.0


def test_local_motion_scores_high() -> None:
    frame = _photo()
    frames = []
    for i in range(17):
        moving = frame.copy()
        cv2.circle(moving, (128, 128), 40, (255, 255, 255) if (i // 4) % 2 else (0, 0, 0), -1)
        frames.append(moving)
    assert nonrigid_motion(frames) > 20.0


def test_too_few_frames_score_zero() -> None:
    assert nonrigid_motion([_photo(64)] * 3) == 0.0
