from collections.abc import Callable

import numpy as np
import pytest

from ltx_face_restore.frames import Frame, to_square, windows


@pytest.mark.parametrize(("height", "width"), [(72, 96), (96, 72), (40, 40), (600, 800)])
def test_to_square_gives_requested_size(height: int, width: int, textured_frame: Callable[..., Frame]) -> None:
    out = to_square(textured_frame(height=height, width=width), 64)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8


def test_to_square_crops_the_center() -> None:
    frame = np.zeros((10, 30, 3), np.uint8)
    frame[:, 10:20] = 255
    np.testing.assert_array_equal(to_square(frame, 10), np.full((10, 10, 3), 255, np.uint8))


def test_windows_drop_the_short_tail(textured_frame: Callable[..., Frame]) -> None:
    frames = [textured_frame(i, 8, 8) for i in range(20)]
    runs = list(windows(frames, 9))
    assert [len(r) for r in runs] == [9, 9]
    assert runs[1][0] is frames[9]


def test_windows_reject_bad_length() -> None:
    with pytest.raises(ValueError, match="positive"):
        list(windows([], 0))
