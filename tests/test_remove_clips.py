"""ltx_face_restore.release.remove_clips, which scripts/remove_clips.py runs, on a tiny fake release."""

import json
from pathlib import Path

import pytest

from ltx_face_restore.release import CardSettings, remove_clips


def source(video: str, channel: str) -> dict[str, str]:
    url = f"https://www.youtube.com/watch?v={video}"
    return {"id": video, "title": f"title {video}", "uploader": channel, "url": url, "license": "CC BY"}


def make_release(root: Path) -> None:
    clips = [("aaaaaaaaaaa", "A", "train"), ("bbbbbbbbbbb", "B", "train"), ("ccccccccccc", "C", "test")]
    manifest = []
    for video, channel, split in clips:
        stem = f"{video}_f0"
        folder = root / "pairs" / split
        (folder / "clean").mkdir(parents=True, exist_ok=True)
        (folder / "reference").mkdir(exist_ok=True)
        copies = 2 if split == "train" else 1
        (folder / "clean" / f"{stem}_w0.mp4").write_bytes(b"x")
        with (folder / "dataset.jsonl").open("a") as pairs, (folder / "degradations.jsonl").open("a") as degr:
            for d in range(copies):
                reference = f"reference/{stem}_w0_d{d}.mp4"
                (folder / reference).write_bytes(b"x")
                pairs.write(json.dumps({"video": f"clean/{stem}_w0.mp4", "reference_video": reference}) + "\n")
                degr.write(json.dumps({"reference_video": reference, "crf": 20}) + "\n")
        manifest.append(
            {
                "clip": f"clips/{stem}.mp4",
                "source": source(video, channel),
                "side": 600,
                "sharpness": 100,
                "motion": 10,
                "split": split,
                "clean": f"pairs/{split}/clean/{stem}_w0.mp4",
            }
        )
    (root / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
    stats = {
        "settings": {
            "min_sharpness": "60.0",
            "min_motion": "5.0",
            "max_clips_per_channel": "15",
            "min_realness": "0.5",
            "min_colourfulness": "5.0",
        },
        "train_copies": 2,
        "download_sections": {"15-315": 3},
    }
    (root / "stats.json").write_text(json.dumps(stats))


def test_removes_a_clip_and_everything_that_lists_it(tmp_path: Path) -> None:
    make_release(tmp_path)
    removals = tmp_path / "removals.json"
    removals.write_text(json.dumps([{"clean": "pairs/train/clean/bbbbbbbbbbb_f0_w0.mp4"}]))

    files = remove_clips(tmp_path, removals, "user/pairs")

    assert sorted(files) == [
        "pairs/train/clean/bbbbbbbbbbb_f0_w0.mp4",
        "pairs/train/reference/bbbbbbbbbbb_f0_w0_d0.mp4",
        "pairs/train/reference/bbbbbbbbbbb_f0_w0_d1.mp4",
    ]
    assert not any((tmp_path / f).exists() for f in files)
    train = (tmp_path / "pairs/train/dataset.jsonl").read_text()
    assert "bbbbbbbbbbb" not in train
    assert len(train.splitlines()) == 2
    assert "bbbbbbbbbbb" not in (tmp_path / "pairs/train/degradations.jsonl").read_text()
    assert "bbbbbbbbbbb" not in (tmp_path / "CREDITS.md").read_text()
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["kept_clips"] == 2
    assert stats["channels"] == 2
    assert stats["removed"]["clips"] == 1
    assert stats["splits"]["train"]["clips"] == 1
    assert "1 clips removed" in (tmp_path / "README.md").read_text()
    assert (tmp_path / "logs/audit-removals.json").exists()


def test_refuses_clips_that_are_not_in_the_release(tmp_path: Path) -> None:
    make_release(tmp_path)
    removals = tmp_path / "removals.json"
    removals.write_text(json.dumps([{"clean": "pairs/train/clean/zzzzzzzzzzz_f0_w0.mp4"}]))
    with pytest.raises(ValueError, match="not in the manifest"):
        remove_clips(tmp_path, removals, None)


def test_card_settings_read_back_the_strings_in_stats_json() -> None:
    stats = {"settings": {"min_sharpness": "60.0", "max_clips_per_channel": "15", "repo_id": "None"}, "train_copies": 2}
    settings = CardSettings.from_stats(stats, None)
    assert settings == CardSettings(min_sharpness=60.0, max_clips_per_channel=15, train_copies=2)
