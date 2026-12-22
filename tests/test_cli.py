import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ltx_face_restore.cli import main
from ltx_face_restore.video import iter_frames


@pytest.mark.ffmpeg
def test_make_pairs_command(tmp_path: Path, make_clip: Callable[..., Path]) -> None:
    make_clip(tmp_path / "clean" / "clip.mp4", num_frames=9)
    main(["make-pairs", str(tmp_path / "clean"), str(tmp_path / "out"), "--size", "64", "--num-frames", "9"])
    [row] = [json.loads(line) for line in (tmp_path / "out" / "dataset.jsonl").read_text().splitlines()]
    assert (tmp_path / "out" / row["reference_video"]).exists()


@pytest.mark.ffmpeg
def test_preview_command_writes_side_by_side(tmp_path: Path, make_clip: Callable[..., Path]) -> None:
    clip = make_clip(tmp_path / "clip.mp4", num_frames=12)
    main(["preview", str(clip), str(tmp_path / "preview.mp4"), "--size", "64", "--num-frames", "9"])
    frames = list(iter_frames(tmp_path / "preview.mp4"))
    assert len(frames) == 9
    assert frames[0].shape == (64, 128, 3)


def test_unknown_command_exits(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["train"])
    assert "invalid choice" in capsys.readouterr().err
