from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from ltx_face_restore.frames import Frame
from ltx_face_restore.video import find_clips, iter_frames, video_fps, write_video


@pytest.mark.ffmpeg
def test_video_round_trip(tmp_path: Path, make_clip: Callable[..., Path]) -> None:
    path = make_clip(tmp_path / "clip.mp4", num_frames=9)
    frames = list(iter_frames(path))
    assert len(frames) == 9
    assert frames[0].shape == (72, 96, 3)
    assert video_fps(path) == pytest.approx(25.0)


def test_reads_folders_of_frames_in_name_order(tmp_path: Path) -> None:
    clip = tmp_path / "clip"
    clip.mkdir()
    for i in (2, 0, 1):
        cv2.imwrite(str(clip / f"{i:04d}.png"), np.full((8, 8, 3), i, np.uint8))
    assert [int(f[0, 0, 0]) for f in iter_frames(clip)] == [0, 1, 2]


@pytest.mark.ffmpeg
def test_find_clips_accepts_videos_and_frame_folders(
    tmp_path: Path, make_clip: Callable[..., Path], textured_frame: Callable[..., Frame]
) -> None:
    make_clip(tmp_path / "a.mp4", num_frames=1)
    (tmp_path / "b").mkdir()
    cv2.imwrite(str(tmp_path / "b" / "0000.png"), textured_frame())
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("not a clip")
    assert [p.name for p in find_clips(tmp_path)] == ["a.mp4", "b"]


@pytest.mark.ffmpeg
def test_write_video_rejects_odd_sizes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="even dimensions"):
        write_video(tmp_path / "odd.mp4", [np.zeros((63, 64, 3), np.uint8)], fps=25.0)


@pytest.mark.ffmpeg
def test_write_video_rejects_mixed_sizes(tmp_path: Path) -> None:
    frames = [np.zeros((64, 64, 3), np.uint8), np.zeros((32, 32, 3), np.uint8)]
    with pytest.raises(ValueError, match="share one size"):
        write_video(tmp_path / "mixed.mp4", frames, fps=25.0)
