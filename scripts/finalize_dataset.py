"""Turn a `build_dataset.py` run into the released dataset: filter, split by channel, build pairs, document.

    uv run python scripts/finalize_dataset.py data/build data/release --workers 24

Steps, all deterministic for a given build:

1. Score every curated clip for non-rigid motion (`ltx_face_restore.quality`), cached in `motion.jsonl`.
2. Keep clips that CLIP scores as a real person (`score_realness.py`, run first), with sharpness >=
   --min-sharpness and motion >= --min-motion; at most
   --max-clips-per-channel per channel, the sharpest first.
3. Split by channel, so no person is in two splits: a channel goes to test or val when
   sha256(channel) mod 100 falls below --test-percent or the next --val-percent.
4. Build (degraded, clean) pairs for each split with its own seed.
5. Write manifest.jsonl, CREDITS.md, stats.json and README.md (the dataset card).

--exclude takes a JSON list of clips to leave out (rows with a "clean" path, like
results/dataset-audit/removals.json), so a rebuild drops the same clips as scripts/remove_clips.py.
"""

import argparse
import json
import logging
import multiprocessing
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from ltx_face_restore.curate import SourceInfo, write_credits
from ltx_face_restore.pairs import PairsConfig, make_pairs
from ltx_face_restore.quality import nonrigid_motion
from ltx_face_restore.release import (
    SPLIT_SEEDS,
    CardSettings,
    Row,
    channel_of,
    excluded_stems,
    quantiles,
    split_of,
    write_card,
)
from ltx_face_restore.video import iter_frames

logger = logging.getLogger("finalize_dataset")


def _motion(path: Path) -> float:
    return nonrigid_motion(iter_frames(path))


def score_motion(build: Path, clips: list[Row], workers: int) -> dict[str, float]:
    cache_path = build / "motion.jsonl"
    cache: dict[str, float] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            cache[row["clip"]] = row["motion"]
    todo = [str(c["clip"]) for c in clips if str(c["clip"]) not in cache]
    logger.info("motion: %d cached, %d to score", len(cache), len(todo))
    spawn = multiprocessing.get_context("spawn")  # OpenCV threads make fork unsafe
    with ProcessPoolExecutor(workers, mp_context=spawn) as pool, cache_path.open("a") as out:
        for clip, motion in zip(
            todo, pool.map(_motion, [build / "curated" / c for c in todo], chunksize=8), strict=True
        ):
            cache[clip] = motion
            out.write(json.dumps({"clip": clip, "motion": motion}) + "\n")
    return cache


def load_realness(build: Path, required: bool) -> dict[str, Row]:
    """Per-clip CLIP realness and colourfulness from scripts/score_realness.py."""
    path = build / "realness.jsonl"
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path} missing: run scripts/score_realness.py first, or pass --min-realness 0")
        return {}
    rows = map(json.loads, path.read_text().splitlines())
    return {row["clip"]: {"realness": row["real"], "colourfulness": row["colourfulness"]} for row in rows}


def select(
    clips: list[Row], motion: dict[str, float], realness: dict[str, Row], args: argparse.Namespace
) -> tuple[list[Row], Counter[str]]:
    reasons: Counter[str] = Counter()
    passed: dict[str, list[Row]] = defaultdict(list)
    excluded = excluded_stems(args.exclude)
    for row in clips:
        scores = realness.get(str(row["clip"]), {"realness": None, "colourfulness": None})
        clip = {**row, "motion": motion[str(row["clip"])], **scores}
        if Path(str(clip["clip"])).stem in excluded:
            reasons["excluded"] += 1
        elif args.min_realness > 0 and (clip["realness"] is None or float(clip["realness"]) < args.min_realness):
            reasons["not a real person"] += 1
        elif clip["colourfulness"] is not None and float(clip["colourfulness"]) < args.min_colourfulness:
            reasons["black and white"] += 1
        elif float(clip["sharpness"]) < args.min_sharpness:
            reasons["soft"] += 1
        elif float(clip["motion"]) < args.min_motion:
            reasons["static"] += 1
        elif int(clip["side"]) < args.min_side:
            reasons["small"] += 1
        else:
            passed[channel_of(clip)].append(clip)
    kept: list[Row] = []
    for channel, group in sorted(passed.items()):
        group.sort(key=lambda c: float(c["sharpness"]), reverse=True)
        reasons["channel cap"] += max(0, len(group) - args.max_clips_per_channel)
        for clip in group[: args.max_clips_per_channel]:
            kept.append({**clip, "split": split_of(channel, args.test_percent, args.val_percent)})
    return sorted(kept, key=lambda c: str(c["clip"])), reasons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path, help="output folder of build_dataset.py")
    parser.add_argument("release", type=Path)
    parser.add_argument("--min-sharpness", type=float, default=60.0)
    parser.add_argument("--min-motion", type=float, default=5.0)
    parser.add_argument("--min-side", type=int, default=512)
    parser.add_argument("--min-realness", type=float, default=0.5, help="CLIP probability of a real person")
    parser.add_argument("--min-colourfulness", type=float, default=5.0, help="below this a clip is black and white")
    parser.add_argument("--max-clips-per-channel", type=int, default=15)
    parser.add_argument("--test-percent", type=int, default=4)
    parser.add_argument("--val-percent", type=int, default=2)
    parser.add_argument("--train-copies", type=int, default=2, help="degraded versions of each training clip")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repo-id", help="Hugging Face dataset repo, for the download commands in the card")
    parser.add_argument("--exclude", type=Path, help="JSON list of clips to leave out, by their clean pair path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    release: Path = args.release
    (release / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(release / "logs" / "finalize.log"), logging.StreamHandler()],
    )
    build: Path = args.build
    clips = [json.loads(line) for line in (build / "curated" / "manifest.jsonl").read_text().splitlines()]
    motion = score_motion(build, clips, args.workers)
    realness = load_realness(build, required=args.min_realness > 0)
    kept, reasons = select(clips, motion, realness, args)
    logger.info("kept %d of %d clips; dropped %s", len(kept), len(clips), dict(reasons))

    staging = release / "staging"
    for split, seed in SPLIT_SEEDS.items():
        split_clips = [c for c in kept if c["split"] == split]
        if not split_clips:
            continue
        folder = staging / split
        folder.mkdir(parents=True, exist_ok=True)
        for clip in split_clips:
            shutil.copy2(build / "curated" / str(clip["clip"]), folder)
        config = PairsConfig(seed=seed, copies=args.train_copies if split == "train" else 1)
        make_pairs(folder, release / "pairs" / split, config, workers=args.workers)
    shutil.rmtree(staging)

    with (release / "manifest.jsonl").open("w") as manifest:
        for clip in kept:
            stem = Path(str(clip["clip"])).stem
            pair = {"clean": f"pairs/{clip['split']}/clean/{stem}_w0.mp4"}
            manifest.write(json.dumps({**clip, **pair}) + "\n")

    sources = {channel_of(c) + str(c["source"]["id"]): SourceInfo(**c["source"]) for c in kept}
    write_credits(release / "CREDITS.md", list(sources.values()))

    latest = {}
    for line in (build / "status.jsonl").read_text().splitlines():
        row = json.loads(line)
        latest[row["id"]] = row
    status = list(latest.values())
    stats: Row = {
        "videos_listed": len(status),
        "videos_downloaded": sum(1 for s in status if s["download"] == "downloaded"),
        "download_outcomes": dict(Counter(str(s["download"]) for s in status)),
        "download_sections": dict(
            Counter(str(s.get("section", "15-315")) for s in status if s["download"] == "downloaded")
        ),
        "candidate_clips": len(clips),
        "kept_clips": len(kept),
        "dropped": dict(reasons),
        "source_videos": len({str(c["source"]["id"]) for c in kept}),
        "channels": len({channel_of(c) for c in kept}),
        "splits": {
            split: {
                "clips": sum(1 for c in kept if c["split"] == split),
                "channels": len({channel_of(c) for c in kept if c["split"] == split}),
            }
            for split in SPLIT_SEEDS
        },
        "crop_side": quantiles([float(c["side"]) for c in kept]),
        "sharpness": quantiles([float(c["sharpness"]) for c in kept]),
        "motion": quantiles([float(c["motion"]) for c in kept]),
        "settings": {k: str(v) for k, v in vars(args).items()},
        "pairs_config": {k: str(v) for k, v in asdict(PairsConfig()).items() if k != "captions"},
        "train_copies": args.train_copies,
    }
    (release / "stats.json").write_text(json.dumps(stats, indent=2))
    for name in (
        "curate_config.json",
        "status.jsonl",
        "build.log",
        "motion.jsonl",
        "realness.jsonl",
        "realness_config.json",
    ):
        if (build / name).exists():
            shutil.copy2(build / name, release / "logs" / name)
    if (build / "runs").exists():
        shutil.copytree(build / "runs", release / "logs" / "runs", dirs_exist_ok=True)
    write_card(release, stats, CardSettings.from_mapping(vars(args)))
    logger.info("release written to %s", release)


if __name__ == "__main__":
    main()
