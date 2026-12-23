import json
import shutil
import subprocess
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from ltx_face_restore.cli import main
from ltx_face_restore.faces import Box, FaceDetector
from ltx_face_restore.frames import Frame
from ltx_face_restore.restore import (
    Crop,
    RestoreConfig,
    Shot,
    blend_windows,
    crops_for,
    cut_crop,
    feather_mask,
    output_size,
    ownership,
    pad_window,
    paste,
    paste_all,
    pick_scale,
    plan_shots,
    plan_windows,
    restore_video,
    scale_crop,
    scan,
    smooth_track,
    track_faces,
)
from ltx_face_restore.video import iter_frames, write_video

FACE = Box(x=260, y=180, w=100, h=100)
SMALL = RestoreConfig(size=64, window=9, overlap=2)


def numbered(count: int, size: int = 8) -> list[Frame]:
    return [np.full((size, size, 3), i % 256, np.uint8) for i in range(count)]


@pytest.mark.parametrize(("length", "window", "overlap"), [(5, 9, 2), (9, 9, 2), (10, 9, 2), (95, 49, 8), (200, 49, 8)])
def test_windows_cover_every_frame_and_overlap(length: int, window: int, overlap: int) -> None:
    starts = plan_windows(length, window, overlap)
    assert starts[0] == 0
    assert min(length, starts[-1] + window) == length
    for a, b in pairwise(starts):
        assert b > a
        assert a + window - b >= overlap


def test_windows_reject_overlap_as_long_as_the_window() -> None:
    with pytest.raises(ValueError, match="overlap"):
        plan_windows(100, 9, 9)


def test_pad_window_plays_backwards() -> None:
    frames = numbered(3)
    assert [int(f[0, 0, 0]) for f in pad_window(frames, 7)] == [0, 1, 2, 1, 0, 1, 2]
    assert len(pad_window(numbered(1), 5)) == 5


@pytest.mark.parametrize("length", [1, 5, 9, 10, 23, 50])
def test_blending_an_identity_restorer_returns_the_input(length: int) -> None:
    seen: list[int] = []

    def identity(frames: list[Frame]) -> list[Frame]:
        seen.append(len(frames))
        return frames

    crops = numbered(length)
    out = list(blend_windows(crops, identity, window=9, overlap=2))
    assert len(out) == length
    assert all(np.array_equal(a, b) for a, b in zip(out, crops, strict=True))
    assert set(seen) == {9}


def test_blending_crossfades_between_windows() -> None:
    calls = iter([0, 200, 100])

    def flat(frames: list[Frame]) -> list[Frame]:
        value = next(calls)
        return [np.full_like(f, value) for f in frames]

    out = [int(f[0, 0, 0]) for f in blend_windows(numbered(20), flat, window=9, overlap=2)]
    assert out[0] == 0
    assert out[-1] == 100
    shared = out[7:9]  # frames covered by the first two windows
    assert 0 < shared[0] < shared[1] < 200


def test_track_faces_follows_each_face_by_overlap() -> None:
    big, small = Box(0, 0, 50, 50), Box(200, 200, 30, 30)
    grown = Box(200, 200, 80, 80)  # overlaps small too little to be the same face
    tracks = track_faces([[], [big, small], [small, big], [grown, Box(2, 2, 50, 50)], [grown]])
    assert tracks == [
        [None, big, big, Box(2, 2, 50, 50), None],
        [None, small, small, None, None],
        [None, None, None, grown, grown],
    ]


def test_track_faces_gives_each_box_to_one_face_only() -> None:
    a, b = Box(0, 0, 100, 100), Box(60, 0, 100, 100)  # each overlaps the box between them
    middle = Box(30, 0, 100, 100)
    tracks = track_faces([[a, b], [middle]])
    assert sum(t[1] == middle for t in tracks) == 1
    assert len(tracks) == 2


def test_plan_shots_keeps_the_largest_faces() -> None:
    left, right = Box(60, 180, 100, 100), Box(420, 180, 90, 90)
    tiny = Box(300, 20, 36, 36)  # a 72 px crop: above min_side, under min_face_ratio of the largest
    detections: list[list[Box]] = [[left, right, tiny]] * 10
    shot = plan_shots(detections, [], (480, 640), SMALL)[0]
    assert len(shot.faces) == 2
    assert [round(crops[0].face_center[0]) for crops in shot.faces] == [110, 465]  # largest first
    one = plan_shots(detections, [], (480, 640), RestoreConfig(size=64, window=9, overlap=2, max_faces=1))[0]
    assert len(one.faces) == 1
    assert one.faces[0][0].side == shot.faces[0][0].side
    every = plan_shots(detections, [], (480, 640), RestoreConfig(size=64, window=9, overlap=2, min_face_ratio=0))[0]
    assert len(every.faces) == 3


def test_plan_shots_skips_a_face_seen_in_too_few_frames() -> None:
    detections: list[list[Box]] = [[FACE, Box(450, 100, 90, 90)]] * 3 + [[FACE]] * 7
    shot = plan_shots(detections, [], (480, 640), SMALL)[0]
    assert len(shot.faces) == 1


def test_smooth_track_fills_gaps() -> None:
    values = smooth_track([Box(0, 0, 10, 10), None, Box(10, 0, 10, 10)], sigma=0)
    assert values[1].tolist() == [10.0, 5.0, 10.0]


def test_crops_stay_inside_the_frame_with_even_sides() -> None:
    values = np.array([[5.0, 5.0, 40.0], [630.0, 470.0, 41.0], [320.0, 240.0, 1000.0]])
    crops = crops_for(values, (480, 640), crop_scale=2.0)
    assert crops[0] == Crop(0, 0, 80)
    assert crops[1] == Crop(558, 398, 82)
    assert crops[2].side == 480
    for crop in crops:
        assert crop.side % 2 == 0
        assert crop.x + crop.side <= 640
        assert crop.y + crop.side <= 480


def test_feather_mask_is_solid_in_the_middle() -> None:
    mask = feather_mask(100, 0.1)
    assert mask.shape == (100, 100, 1)
    assert mask[50, 50, 0] == pytest.approx(1.0)
    assert mask[0, 0, 0] < 0.01


def test_paste_of_an_unchanged_crop_keeps_the_frame() -> None:
    frame = np.random.default_rng(0).integers(0, 256, (600, 700, 3), dtype=np.uint8)
    crop = Crop(50, 40, 512)
    face = cut_crop(frame, crop, 512)
    assert np.array_equal(paste(frame, face, crop, feather_mask(512, 0.12)), frame)


def test_shots_without_a_face_are_left_alone() -> None:
    detections: list[list[Box]] = [[FACE]] * 10 + [[]] * 10
    shots = plan_shots(detections, [10], (480, 640), SMALL)
    assert len(shots[0].faces) == 1
    assert len(shots[0].faces[0]) == 10
    assert shots[1].faces == []


def test_crops_remember_the_face_center_when_pushed_inside_the_frame() -> None:
    crop = crops_for(np.array([[20.0, 30.0, 50.0]]), (480, 640), 2.0)[0]
    assert (crop.x, crop.y) == (0, 0)
    assert crop.face_center == (20.0, 30.0)
    assert scale_crop(crop, 2.0, (960, 1280)).face_center == (40.0, 60.0)
    assert Crop(0, 0, 100).face_center == (50.0, 50.0)


def test_ownership_gives_each_pixel_to_the_nearer_face() -> None:
    left = Crop(0, 0, 200, center=(100.0, 100.0))
    right = Crop(100, 0, 200, center=(200.0, 100.0))
    weight = ownership(left, [right], seam=0.1)[..., 0]
    assert weight.shape == (200, 200)
    assert weight[100, 100] == 1.0  # its own face center
    assert weight[100, 199] == 0.0  # the other face center
    assert 0.3 < weight[100, 150] < 0.7  # the seam, halfway between the centers


def test_paste_all_keeps_each_face_on_its_own_side() -> None:
    frame = np.full((200, 300, 3), 100, np.uint8)
    left = Crop(0, 0, 200, center=(100.0, 100.0))
    right = Crop(100, 0, 200, center=(200.0, 100.0))
    black, white = np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 255, np.uint8)
    solid = np.ones((200, 200, 1), np.float32)
    out = paste_all(
        frame,
        [(black, left, solid * ownership(left, [right], 0.1)), (white, right, solid * ownership(right, [left], 0.1))],
    )
    assert out[100, 100].max() == 0
    assert out[100, 200].min() == 255
    assert 0 < out[100, 150, 0] < 255  # a soft seam, not a hard edge
    assert np.array_equal(paste_all(frame, []), frame)


def two_scenes(count: int = 30) -> list[Frame]:
    frames = []
    for i in range(count):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:] = (40, 80, 120) if i < count // 2 else (200, 160, 40)
        frame[200:260, 280:340] = 255
        frames.append(frame)
    return frames


def test_scan_finds_the_cut(fixed_detector: Callable[[list[Box]], FaceDetector]) -> None:
    detections, cuts, shape = scan(two_scenes(), fixed_detector([FACE]), cut_threshold=27.0)
    assert len(detections) == 30
    assert cuts == [15]
    assert shape == two_scenes()[0].shape[:2]


@pytest.mark.ffmpeg
def test_restore_video_pastes_restored_faces(
    tmp_path: Path, fixed_detector: Callable[[list[Box]], FaceDetector]
) -> None:
    source = tmp_path / "in.mp4"
    write_video(source, two_scenes(), fps=25.0, crf=0)

    def black(frames: list[Frame]) -> list[Frame]:
        return [np.zeros_like(f) for f in frames]

    output = tmp_path / "out.mp4"
    shots = restore_video(source, output, fixed_detector([FACE]), black, SMALL)
    assert [(s.start, s.end) for s in shots] == [(0, 15), (15, 30)]
    frames = list(iter_frames(output))
    assert len(frames) == 30
    assert frames[0].shape == (480, 640, 3)
    assert frames[0][230, 310].max() < 30  # the face center is now black
    assert abs(int(frames[0][10, 10, 0]) - 40) < 10  # the background is unchanged


@pytest.mark.ffmpeg
def test_restore_video_restores_every_face(tmp_path: Path, fixed_detector: Callable[[list[Box]], FaceDetector]) -> None:
    source = tmp_path / "in.mp4"
    write_video(source, two_scenes(10), fps=25.0, crf=0)
    restored_windows: list[int] = []

    def black(frames: list[Frame]) -> list[Frame]:
        restored_windows.append(len(frames))
        return [np.zeros_like(f) for f in frames]

    left, right = Box(60, 180, 100, 100), Box(440, 180, 100, 100)  # crops overlap in the middle
    output = tmp_path / "out.mp4"
    shots = restore_video(source, output, fixed_detector([left, right]), black, SMALL)
    assert len(shots[0].faces) == 2
    assert len(restored_windows) == 4  # two windows of 9 frames for each of the two faces
    frame = next(iter_frames(output))
    assert frame[230, 110].max() < 30
    assert frame[230, 490].max() < 30


@pytest.mark.ffmpeg
def test_show_crops_draws_the_box(tmp_path: Path, fixed_detector: Callable[[list[Box]], FaceDetector]) -> None:
    source = tmp_path / "in.mp4"
    write_video(source, two_scenes(10), fps=25.0, crf=0)
    output = tmp_path / "crops.mp4"
    restore_video(source, output, fixed_detector([FACE]), None, SMALL)
    frame = next(iter_frames(output))
    crop = crops_for(np.array([[*FACE.center, FACE.side]]), (480, 640), 2.0)[0]
    edge = frame[crop.y + crop.side // 2, crop.x]
    assert edge[1] > 200
    assert edge[0] < 60


@pytest.mark.ffmpeg
def test_restore_video_keeps_the_audio(tmp_path: Path, fixed_detector: Callable[[list[Box]], FaceDetector]) -> None:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    assert ffmpeg is not None  # the ffmpeg marker checks both
    assert ffprobe is not None
    silent = tmp_path / "silent.mp4"
    write_video(silent, two_scenes(10), fps=25.0)
    source = tmp_path / "in.mp4"
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(silent), "-f", "lavfi", "-i", "sine=duration=1",
         "-c:v", "copy", "-c:a", "aac", "-shortest", str(source)],
        check=True,
    )  # fmt: skip
    output = tmp_path / "out.mp4"
    restore_video(source, output, fixed_detector([FACE]), lambda frames: frames, SMALL)
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    kinds = {s["codec_type"] for s in json.loads(probe.stdout)["streams"]}
    assert kinds == {"video", "audio"}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"size": 500}, "divisible by 32"),
        ({"window": 48}, "8k \\+ 1"),
        ({"overlap": 49}, "overlap"),
        ({"scale": 0.0}, "scale must be above 0"),
        ({"crop_scale": -1.0}, "crop_scale"),
    ],
)
def test_restore_config_rejects_settings_ltx_cannot_use(options: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RestoreConfig(**options)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["0", "-1", "big"])
def test_restore_rejects_a_bad_scale_before_reading_the_video(
    tmp_path: Path, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["restore", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4"), "--show-crops", "--scale", value])
    assert stopped.value.code == 2  # argparse usage error, raised before any work
    assert "--scale" in capsys.readouterr().err


def test_restore_needs_models_unless_showing_crops(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--models and --lora"):
        main(["restore", str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4")])


def shots_with_side(side: int) -> list[Shot]:
    return [Shot(0, 3, [[Crop(0, 0, side)] * 3]), Shot(3, 5, [])]


@pytest.mark.parametrize(
    ("scale", "side", "shape", "expected"),
    [
        (1.0, 100, (360, 640), 1.0),
        (2.0, 100, (360, 640), 2.0),
        (None, 256, (360, 640), 2.0),  # auto: 512 / 256
        (None, 600, (1080, 1920), 1.0),  # auto never shrinks
        (None, 64, (360, 640), 4.0),  # auto stops at max_scale
        (None, 100, (1080, 1920), 2.0),  # and at a 3840 px output
        (3.0, 100, (1080, 1920), 2.0),
    ],
)
def test_pick_scale(scale: float | None, side: int, shape: tuple[int, int], expected: float) -> None:
    config = RestoreConfig(scale=scale)
    assert pick_scale(shots_with_side(side), shape, config) == pytest.approx(expected)


def test_scaled_crops_stay_inside_an_even_output() -> None:
    size = output_size((361, 641), 1.5)
    assert size == (540, 960)
    crop = scale_crop(Crop(500, 300, 60), 1.5, size)
    assert crop.side % 2 == 0
    assert crop.x + crop.side <= size[1]
    assert crop.y + crop.side <= size[0]


@pytest.mark.ffmpeg
def test_restore_video_can_enlarge_the_output(
    tmp_path: Path, fixed_detector: Callable[[list[Box]], FaceDetector]
) -> None:
    source = tmp_path / "in.mp4"
    write_video(source, two_scenes(), fps=25.0, crf=0)

    def black(frames: list[Frame]) -> list[Frame]:
        return [np.zeros_like(f) for f in frames]

    output = tmp_path / "out.mp4"
    config = RestoreConfig(size=64, window=9, overlap=2, scale=2.0)
    restore_video(source, output, fixed_detector([FACE]), black, config)
    frames = list(iter_frames(output))
    assert frames[0].shape == (960, 1280, 3)
    assert frames[0][460, 620].max() < 30  # the face center, at twice the coordinates
    assert abs(int(frames[0][20, 20, 0]) - 40) < 10  # the background is only enlarged
