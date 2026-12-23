"""The released dataset: splits, the dataset card, and removing clips from a release.

Shared by scripts/finalize_dataset.py, which builds a release, and scripts/remove_clips.py, which drops clips
from one in place.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from ltx_face_restore.curate import SourceInfo, write_credits

SPLIT_SEEDS = {"train": 0, "val": 1, "test": 2}
Row = dict[str, Any]


@dataclass(frozen=True)
class CardSettings:
    """The build settings the dataset card reports."""

    repo_id: str | None = None
    train_copies: int = 2
    min_sharpness: float = 60.0
    min_motion: float = 5.0
    max_clips_per_channel: int = 15
    min_realness: float = 0.5
    min_colourfulness: float = 5.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> CardSettings:
        kinds = {"repo_id": str, "train_copies": int, "max_clips_per_channel": int}
        known = {}
        for field in fields(cls):
            value = values.get(field.name)
            if value is None or value == "None":
                continue
            known[field.name] = kinds.get(field.name, float)(value)
        return cls(**known)

    @classmethod
    def from_stats(cls, stats: Row, repo_id: str | None) -> CardSettings:
        """Settings recorded in a release's stats.json, which stores every value as a string."""
        values = dict(stats.get("settings", {}))
        values["train_copies"] = stats.get("train_copies", values.get("train_copies", 2))
        if repo_id:
            values["repo_id"] = repo_id
        return cls.from_mapping(values)


def channel_of(clip: Row) -> str:
    return str(clip["source"]["uploader"])


def split_of(channel: str, test_percent: int, val_percent: int) -> str:
    bucket = int(hashlib.sha256(channel.encode()).hexdigest(), 16) % 100
    if bucket < test_percent:
        return "test"
    if bucket < test_percent + val_percent:
        return "val"
    return "train"


def excluded_stems(path: Path | None) -> set[str]:
    """Clip stems (`<video>_f<start>`) listed in an exclude file of rows with a `clean` pair path."""
    if path is None:
        return set()
    return {Path(str(row["clean"])).stem.removesuffix("_w0") for row in json.loads(path.read_text())}


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {
        "min": min(values),
        "p25": cuts[4],
        "median": statistics.median(values),
        "p75": cuts[14],
        "max": max(values),
    }


def version_notes(stats: Row) -> list[str]:
    removed = stats.get("removed")
    if not removed:
        return []
    return [
        "## Versions",
        "",
        f"- **v2:** {removed['clips']} clips removed after an audit found that their faces come from footage",
        "  the uploader did not film (TV, sports broadcasts, films, celebrity photos), so the CC BY label on those",
        "  videos may not be theirs to give. The list and reasons are in `logs/audit-removals.json` and",
        "  [results/dataset-audit](https://github.com/JonathanColetti/ltx-face-restore/tree/main/results/dataset-audit).",
        "  Every other clip, pair and degradation is unchanged.",
        f"- **v1:** {removed['clips_before']} clips.",
        "",
    ]


def write_card(release: Path, stats: Row, settings: CardSettings) -> None:
    """Write README.md, the dataset card, from stats.json and the build settings."""
    splits = stats["splits"]
    total = sum(s["clips"] for s in splits.values())
    repo = settings.repo_id or "<user>/ltx-face-restore-pairs"
    lines = [
        "---",
        "license: cc-by-3.0",
        "task_categories:",
        "- video-to-video",
        "tags:",
        "- face-restoration",
        "- video-restoration",
        "- ltx-video",
        "- ic-lora",
        "pretty_name: LTX face restore pairs",
        "size_categories:",
        "- 1K<n<10K",
        "---",
        "",
        "# LTX face restore pairs",
        "",
        f"{total} short face clips (512x512, 49 frames), each paired with a synthetically degraded copy, for",
        "training the [ltx-face-restore](https://github.com/JonathanColetti/ltx-face-restore) IC-LoRA.",
        "",
        "Every clip is cut from a YouTube video that its uploader published under Creative Commons",
        "Attribution (CC BY). The source list comes from [TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH),",
        "and the license of each video was checked again at download time. Credits for every source are in",
        "[CREDITS.md](CREDITS.md). Where each clip comes from, and its scores, are in `manifest.jsonl`.",
        "",
        "## Splits",
        "",
        "Splits are by channel, so no person appears in two splits.",
        "",
        "| split | clips | channels | degraded copies per clip | degradation seed |",
        "|---|---|---|---|---|",
        *(
            f"| {name} | {s['clips']} | {s['channels']} | {settings.train_copies if name == 'train' else 1} "
            f"| {SPLIT_SEEDS[name]} |"
            for name, s in splits.items()
        ),
        "",
        *version_notes(stats),
        "## Use it",
        "",
        "```bash",
        f"hf download {repo} --repo-type dataset --local-dir ltx-face-restore-pairs",
        f'hf download {repo} --repo-type dataset --include "pairs/test/*" --local-dir ltx-face-restore-pairs',
        "```",
        "",
        "`pairs/<split>/dataset.jsonl` is the video, reference and caption list that the IC-LoRA",
        "preprocessing in ltx-trainer reads, with paths relative to the split folder.",
        "`scripts/train_on_gpu.sh` in the GitHub repo downloads this dataset, preprocesses and trains on it.",
        "To score a restoration model, run",
        "`scripts/evaluate.py` on `pairs/test`. Its first 40 clips are the published benchmark.",
        "",
        "The LoRA trained on this dataset is",
        "[JonathanColetti/ltx-face-restore-ic-lora](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora).",
        "",
        "## Layout",
        "",
        "```",
        "pairs/<split>/clean/*.mp4          clean targets",
        "pairs/<split>/reference/*.mp4      degraded inputs",
        "pairs/<split>/dataset.jsonl        {video, reference_video, caption}, ltx-trainer format",
        "pairs/<split>/degradations.jsonl   degradation parameters per reference clip",
        "manifest.jsonl                     source, crop, sharpness and motion per clip",
        "logs/                              build logs, versions and settings",
        "```",
        "",
        "## How it was built",
        "",
        "1. Download a section of each video at 1080p or more (`scripts/build_dataset.py`). Seconds downloaded,",
        "   with video counts: "
        + ", ".join(f"{k.replace('-', ' to ')} s ({v} videos)" for k, v in stats["download_sections"].items())
        + ".",
        "2. Cut windows of 49 frames with one main, steady face whose square crop is at least 512 px,",
        "   within one scene, and at most 5 per video (`ltx_face_restore.curate`).",
        f"3. Keep clips with face sharpness >= {settings.min_sharpness}, real motion >= {settings.min_motion}",
        f"   (drops slideshows of still photos) and at most {settings.max_clips_per_channel} per channel.",
        f"   Drop clips that CLIP (ViT-B-32, LAION-2B) scores below {settings.min_realness} as",
        '   "a photo of a real person": cartoons, anime, game footage, posters and apparent young children',
        "   (`scripts/score_realness.py`), and black and white clips"
        f" (colourfulness below {settings.min_colourfulness}).",
        "4. Degrade each clean clip with one set of blur, resize, noise, JPEG and H.264 settings per clip",
        "   (`ltx_face_restore.degrade`).",
        "",
        "## Responsible use",
        "",
        "These are real people. Do not use this dataset to identify people or to make deepfakes. If you",
        "appear in a clip and want it removed, open an issue on the GitHub repository and it will be",
        "removed from the next version.",
        "",
        "Clips of apparent children are excluded: they cannot consent, and the source videos were posted by",
        "adults. The filter is a CLIP score, so it reliably drops babies and young children but",
        "cannot tell a teenager from a young adult. The model was not trained or evaluated on the faces of children.",
        "",
    ]
    (release / "README.md").write_text("\n".join(lines))


def read_jsonl(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def remove_clips(release: Path, removals: Path, repo_id: str | None) -> list[str]:
    """Remove the clips listed in `removals` from a release in place and return the files deleted.

    The removals file is a JSON list of rows with a `clean` pair path. Every other clip, pair and degradation
    is kept as it is. CREDITS.md, stats.json and the card are written again from what is left.
    """
    drop = {str(row["clean"]) for row in json.loads(removals.read_text())}
    manifest = read_jsonl(release / "manifest.jsonl")
    unknown = drop - {str(row["clean"]) for row in manifest}
    if unknown:
        raise ValueError(f"{len(unknown)} clips to remove are not in the manifest, e.g. {sorted(unknown)[0]}")
    files: list[str] = []
    for split in SPLIT_SEEDS:
        folder = release / "pairs" / split
        if not (folder / "dataset.jsonl").exists():
            continue
        pairs = read_jsonl(folder / "dataset.jsonl")
        gone = [p for p in pairs if f"pairs/{split}/{p['video']}" in drop]
        references = {str(p["reference_video"]) for p in gone}
        files += sorted({f"pairs/{split}/{p['video']}" for p in gone})
        files += sorted(f"pairs/{split}/{r}" for r in references)
        write_jsonl(folder / "dataset.jsonl", [p for p in pairs if p not in gone])
        degradations = read_jsonl(folder / "degradations.jsonl")
        write_jsonl(folder / "degradations.jsonl", [d for d in degradations if d["reference_video"] not in references])
    for name in files:
        (release / name).unlink(missing_ok=True)

    kept = [row for row in manifest if str(row["clean"]) not in drop]
    write_jsonl(release / "manifest.jsonl", kept)
    sources = {channel_of(c) + str(c["source"]["id"]): SourceInfo(**c["source"]) for c in kept}
    write_credits(release / "CREDITS.md", list(sources.values()))

    stats = json.loads((release / "stats.json").read_text())
    stats["removed"] = {
        "clips": len(manifest) - len(kept),
        "clips_before": len(manifest),
        "list": "logs/audit-removals.json",
    }
    stats["kept_clips"] = len(kept)
    stats["source_videos"] = len({str(c["source"]["id"]) for c in kept})
    stats["channels"] = len({channel_of(c) for c in kept})
    stats["splits"] = {
        split: {
            "clips": sum(1 for c in kept if c["split"] == split),
            "channels": len({channel_of(c) for c in kept if c["split"] == split}),
        }
        for split in SPLIT_SEEDS
    }
    for key, field in (("crop_side", "side"), ("sharpness", "sharpness"), ("motion", "motion")):
        stats[key] = quantiles([float(c[field]) for c in kept])
    (release / "stats.json").write_text(json.dumps(stats, indent=2))
    (release / "logs").mkdir(exist_ok=True)
    shutil.copy2(removals, release / "logs" / "audit-removals.json")
    (release / "logs" / "removed-files.txt").write_text("".join(f + "\n" for f in files))
    write_card(release, stats, CardSettings.from_stats(stats, repo_id))
    return files
