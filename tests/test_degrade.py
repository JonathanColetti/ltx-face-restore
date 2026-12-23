from collections.abc import Callable

import numpy as np
import pytest

from ltx_face_restore.degrade import DegradationParams, DegradationRanges, degrade_frame, degrade_frames, sample_params
from ltx_face_restore.frames import Frame


def mild() -> DegradationParams:
    return DegradationParams(
        blur_sigma=1.5,
        downscale=2.0,
        upscale_interpolation="cubic",
        noise_sigma=5.0,
        jpeg_quality=60,
        crf=28,
    )


def detail(frame: np.ndarray) -> float:
    """Mean absolute horizontal gradient, a proxy for high frequency content."""
    return float(np.abs(np.diff(frame.astype(np.int16), axis=1)).mean())


def test_integer_ranges_include_both_ends() -> None:
    """jpeg_quality and crf ranges are inclusive, so a one value range must give that value."""
    tight = DegradationRanges(jpeg_quality=(30, 30), crf=(38, 38))
    p = sample_params(np.random.default_rng(0), tight)
    assert (p.jpeg_quality, p.crf) == (30, 38)

    narrow = DegradationRanges(jpeg_quality=(94, 95), crf=(37, 38))
    rng = np.random.default_rng(0)
    draws = [sample_params(rng, narrow) for _ in range(100)]
    assert {d.jpeg_quality for d in draws} == {94, 95}
    assert {d.crf for d in draws} == {37, 38}


def test_float_ranges_are_respected_when_they_are_a_single_value() -> None:
    fixed = DegradationRanges(blur_sigma=(1.5, 1.5), downscale=(2.0, 2.0), noise_sigma=(0.0, 0.0))
    p = sample_params(np.random.default_rng(0), fixed)
    assert (p.blur_sigma, p.downscale, p.noise_sigma) == (1.5, 2.0, 0.0)


def test_sampling_is_reproducible() -> None:
    assert sample_params(np.random.default_rng(7)) == sample_params(np.random.default_rng(7))


def test_degraded_frame_keeps_size_and_dtype(textured_frame: Callable[..., Frame]) -> None:
    frame = textured_frame(height=96, width=80)
    out = degrade_frame(frame, mild(), np.random.default_rng(0))
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_degradation_removes_detail(textured_frame: Callable[..., Frame]) -> None:
    frame = textured_frame()
    assert detail(degrade_frame(frame, mild(), np.random.default_rng(0))) < 0.5 * detail(frame)


def test_degradation_is_deterministic_for_a_seed(textured_frame: Callable[..., Frame]) -> None:
    frame = textured_frame()
    a = degrade_frame(frame, mild(), np.random.default_rng(3))
    b = degrade_frame(frame, mild(), np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)


def test_identical_frames_degrade_alike_without_noise(textured_frame: Callable[..., Frame]) -> None:
    params = DegradationParams(
        blur_sigma=1.0,
        downscale=3.0,
        upscale_interpolation="linear",
        noise_sigma=0.0,
        jpeg_quality=50,
        crf=30,
    )
    frame = textured_frame()
    first, *rest = degrade_frames([frame, frame, frame], params, np.random.default_rng(0))
    for later in rest:
        np.testing.assert_array_equal(first, later)


@pytest.mark.parametrize("bad", [np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.uint8)])
def test_rejects_malformed_frames(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="uint8 HxWx3"):
        degrade_frame(bad, mild(), np.random.default_rng(0))
