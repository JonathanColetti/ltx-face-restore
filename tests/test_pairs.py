import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from ltx_face_restore.pairs import PairsConfig, make_pairs
from ltx_face_restore.video import iter_frames

SMALL = PairsConfig(size=64, num_frames=9)


@pytest.mark.ffmpeg
def test_make_pairs_writes_trainer_dataset(tmp_path: Path, make_clip: Callable[..., Path]) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    make_clip(clean / "long.mp4", num_frames=20)
    make_clip(clean / "short.mp4", num_frames=5)
    out = tmp_path / "pairs"

    count = make_pairs(clean, out, replace(SMALL, copies=2, captions={"long.mp4": "a face"}))

    rows = [json.loads(line) for line in (out / "dataset.jsonl").read_text().splitlines()]
    assert count == len(rows) == 4
    assert {tuple(row) for row in rows} == {("video", "reference_video", "caption")}
    assert {row["caption"] for row in rows} == {"a face"}
    assert {Path(row["reference_video"]).name for row in rows} == {
        "long_w0_d0.mp4",
        "long_w0_d1.mp4",
        "long_w1_d0.mp4",
        "long_w1_d1.mp4",
    }
    for row in rows:
        assert not Path(row["video"]).is_absolute()
        target, reference = list(iter_frames(out / row["video"])), list(iter_frames(out / row["reference_video"]))
        assert len(target) == len(reference) == 9
        assert target[0].shape == reference[0].shape == (64, 64, 3)
    assert len((out / "degradations.jsonl").read_text().splitlines()) == 4


@pytest.mark.ffmpeg
def test_make_pairs_is_reproducible(tmp_path: Path, make_clip: Callable[..., Path]) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    make_clip(clean / "clip.mp4", num_frames=9)
    make_clip(clean / "other.mp4", num_frames=9)
    make_pairs(clean, tmp_path / "a", replace(SMALL, seed=5))
    make_pairs(clean, tmp_path / "b", replace(SMALL, seed=5), workers=2)
    logs = [(tmp_path / d / "degradations.jsonl").read_text() for d in "ab"]
    assert logs[0] == logs[1]
    assert len(logs[0].splitlines()) == 2


def test_make_pairs_needs_clips(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        make_pairs(tmp_path, tmp_path / "out", PairsConfig())


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: PairsConfig(size=500), "divisible by 32"),
        (lambda: PairsConfig(num_frames=48), "8k \\+ 1"),
        (lambda: PairsConfig(copies=0), "at least 1"),
    ],
)
def test_config_enforces_ltx_constraints(build: Callable[[], PairsConfig], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build()
