import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from ltx_face_restore.curate import (
    CurateConfig,
    Sample,
    SourceInfo,
    curate,
    dominant_face,
    evaluate_window,
    face_sharpness,
    is_cc_by,
    load_source_info,
    scan,
    select_windows,
    write_credits,
)
from ltx_face_restore.faces import Box, FaceDetector
from ltx_face_restore.frames import Frame
from ltx_face_restore.video import iter_frames, write_video

SMALL = CurateConfig(size=64, num_frames=9, detect_every=3, min_sharpness=10.0)
FACE = Box(x=40, y=30, w=40, h=40)


def sharp_samples(count: int, face: Box | None = FACE, step: int = 3) -> dict[int, Sample]:
    return {i: Sample(face, 500.0) for i in range(0, count, step)}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Creative Commons Attribution license (reuse allowed)", True),
        ("CC BY 4.0", True),
        ("CC BY-NC 4.0", False),
        ("Creative Commons Attribution-ShareAlike 4.0", False),
        ("Creative Commons Attribution-NoDerivs 3.0", False),
        (None, False),
        ("", False),
    ],
)
def test_is_cc_by(text: str | None, expected: bool) -> None:
    assert is_cc_by(text) is expected


def test_load_source_info_reads_yt_dlp_sidecar(tmp_path: Path) -> None:
    video = tmp_path / "abc123.mp4"
    info = {
        "id": "abc123",
        "title": "A talk",
        "uploader": "Someone",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "license": "Creative Commons Attribution license (reuse allowed)",
    }
    (tmp_path / "abc123.info.json").write_text(json.dumps(info))
    source = load_source_info(video)
    assert source is not None
    assert (source.id, source.uploader, source.url) == ("abc123", "Someone", info["webpage_url"])


def test_load_source_info_skips_unlicensed_unless_overridden(tmp_path: Path) -> None:
    video = tmp_path / "mine.mp4"
    assert load_source_info(video) is None
    source = load_source_info(video, license_override="own recording, signed release")
    assert source is not None
    assert source.license == "own recording, signed release"


def test_dominant_face_rejects_two_similar_faces() -> None:
    big, small = Box(0, 0, 100, 100), Box(0, 0, 20, 20)
    assert dominant_face([small, big], 0.25) == big
    assert dominant_face([big, Box(0, 0, 90, 90)], 0.25) is None
    assert dominant_face([], 0.25) is None


def test_face_sharpness_drops_with_blur(textured_frame: Callable[..., Frame]) -> None:
    frame = textured_frame(height=128, width=128)
    box = Box(16, 16, 96, 96)
    blurred = np.asarray(cv2.GaussianBlur(frame, (0, 0), 3), dtype=np.uint8)
    assert face_sharpness(blurred, box) < 0.1 * face_sharpness(frame, box)


def test_window_needs_a_face_on_every_sample() -> None:
    samples = sharp_samples(9)
    assert evaluate_window(0, samples, (128, 160), SMALL) is not None
    samples[3] = Sample(None, 0.0)
    assert evaluate_window(0, samples, (128, 160), SMALL) is None


def test_window_rejects_small_faces_blur_and_motion() -> None:
    shape = (128, 160)
    tiny = sharp_samples(9, Box(40, 30, 20, 20))
    assert evaluate_window(0, tiny, shape, SMALL) is None
    blurry = {i: Sample(FACE, 1.0) for i in range(0, 9, 3)}
    assert evaluate_window(0, blurry, shape, SMALL) is None
    moving = {0: Sample(FACE, 500.0), 3: Sample(Box(80, 30, 40, 40), 500.0), 6: Sample(FACE, 500.0)}
    assert evaluate_window(0, moving, shape, SMALL) is None


def test_window_fields_are_json_native() -> None:
    numpy_face = Box(*(np.float32(v) for v in (40, 30, 40, 40)))  # type: ignore[arg-type]
    samples = {i: Sample(numpy_face, float(np.float32(500))) for i in range(0, 9, 3)}
    window = evaluate_window(0, samples, (128, 160), SMALL)
    assert window is not None
    json.dumps(asdict(window))  # what curate_video writes to manifest.jsonl


def test_window_crop_stays_inside_the_frame() -> None:
    edge = sharp_samples(9, Box(0, 0, 40, 40))
    window = evaluate_window(0, edge, (128, 160), SMALL)
    assert window is not None
    assert (window.x, window.y, window.side) == (0, 0, 80)


def test_select_windows_respects_cuts_and_limit() -> None:
    samples = sharp_samples(60)
    windows = select_windows(samples, cuts=[10], count=60, shape=(128, 160), config=SMALL)
    assert all(not (w.start < 10 < w.start + SMALL.num_frames) for w in windows)
    assert len(windows) == SMALL.max_clips_per_source
    assert [w.start for w in windows] == sorted(w.start for w in windows)


def test_scan_finds_hard_cuts(fixed_detector: Callable[[list[Box]], FaceDetector]) -> None:
    dark, bright = np.zeros((36, 64, 3), np.uint8), np.full((36, 64, 3), 255, np.uint8)
    frames = [dark] * 5 + [bright] * 5
    _, cuts, count, shape = scan(frames, fixed_detector([]), SMALL)
    assert (cuts, count, shape) == ([5], 10, (36, 64))


@pytest.mark.ffmpeg
def test_curate_writes_clips_manifest_and_credits(
    tmp_path: Path, textured_frame: Callable[..., Frame], fixed_detector: Callable[[list[Box]], FaceDetector]
) -> None:
    sources = tmp_path / "sources"
    frames = [textured_frame(0, 128, 160)] * 20  # a static shot: random frames would all read as cuts
    write_video(sources / "cc.mp4", frames, fps=25.0, crf=0)
    info = {"id": "cc", "title": "Talk", "uploader": "Ana", "license": "CC BY 4.0", "webpage_url": "https://x/cc"}
    (sources / "cc.info.json").write_text(json.dumps(info))
    write_video(sources / "nc.mp4", frames, fps=25.0, crf=0)
    (sources / "nc.info.json").write_text(
        json.dumps({**info, "id": "nc", "license": "CC BY-NC 4.0", "webpage_url": "https://x/nc"})
    )

    out = tmp_path / "out"
    count = curate(sources, out, fixed_detector([FACE]), SMALL)

    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert count == len(rows) == 2
    assert {row["source"]["id"] for row in rows} == {"cc"}
    for row in rows:
        clip = list(iter_frames(out / row["clip"]))
        assert len(clip) == 9
        assert clip[0].shape == (64, 64, 3)
    credits_text = (out / "CREDITS.md").read_text()
    assert "[Talk](https://x/cc) by Ana, CC BY 4.0" in credits_text
    assert "x/nc" not in credits_text


def test_write_credits_escapes_brackets_in_titles(tmp_path: Path) -> None:
    source = SourceInfo(
        id="abc",
        title="Max Brooks [REVIEW] part 1]",
        uploader="Someone",
        url="https://www.youtube.com/watch?v=abc",
        license="Creative Commons Attribution license (reuse allowed)",
    )
    write_credits(tmp_path / "CREDITS.md", [source])
    line = (tmp_path / "CREDITS.md").read_text().splitlines()[-1]
    assert line.startswith(r"- [Max Brooks \[REVIEW\] part 1\]](https://www.youtube.com/watch?v=abc) by Someone")
