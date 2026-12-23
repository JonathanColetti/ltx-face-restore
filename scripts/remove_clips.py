"""Remove clips from a released dataset in place, keeping every other clip, pair and degradation as it is.

    uv run python scripts/remove_clips.py data/release results/dataset-audit/removals.json --repo-id user/pairs

The removals file is a JSON list of rows with a `clean` pair path (pairs/<split>/clean/<stem>_w0.mp4). The
release folder needs its list files (manifest.jsonl, stats.json, pairs/*/dataset.jsonl and degradations.jsonl).
Its videos are optional: any that are present are deleted. The paths of every video to delete, local or not,
are written to logs/removed-files.txt, for deleting them from a hosted copy. CREDITS.md, stats.json and the
dataset card are written again from what is left.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from finalize_dataset import SPLIT_SEEDS, Row, channel_of, quantiles, write_card  # noqa: E402

from ltx_face_restore.curate import SourceInfo, write_credits  # noqa: E402


def read_jsonl(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def settings_namespace(stats: Row, repo_id: str | None) -> argparse.Namespace:
    def typed(value: str) -> object:
        for kind in (int, float):
            try:
                return kind(value)
            except ValueError:
                pass
        return value

    settings = {k: typed(str(v)) for k, v in stats["settings"].items()}
    settings["train_copies"] = stats.get("train_copies", settings.get("train_copies", 2))
    return argparse.Namespace(**{**settings, "repo_id": repo_id or settings.get("repo_id")})


def remove(release: Path, removals: Path, repo_id: str | None) -> list[str]:
    drop = {str(row["clean"]) for row in json.loads(removals.read_text())}
    manifest = read_jsonl(release / "manifest.jsonl")
    unknown = drop - {str(row["clean"]) for row in manifest}
    if unknown:
        raise SystemExit(f"{len(unknown)} clips to remove are not in the manifest, e.g. {sorted(unknown)[0]}")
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
    write_card(release, stats, settings_namespace(stats, repo_id))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release", type=Path)
    parser.add_argument("removals", type=Path)
    parser.add_argument("--repo-id", help="Hugging Face dataset repo, for the download commands in the card")
    args = parser.parse_args()
    files = remove(args.release, args.removals, args.repo_id)
    print(f"removed {len(files)} files; list in {args.release / 'logs' / 'removed-files.txt'}")  # noqa: T201


if __name__ == "__main__":
    main()
