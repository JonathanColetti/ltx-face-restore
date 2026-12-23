"""Remove clips from a released dataset in place, keeping every other clip, pair and degradation as it is.

    uv run python scripts/remove_clips.py data/release results/dataset-audit/removals.json --repo-id user/pairs

The removals file is a JSON list of rows with a `clean` pair path (pairs/<split>/clean/<stem>_w0.mp4). The
release folder needs its list files (manifest.jsonl, stats.json, pairs/*/dataset.jsonl and degradations.jsonl).
Its videos are optional: any that are present are deleted. The paths of every video to delete, local or not,
are written to logs/removed-files.txt, for deleting them from a hosted copy. CREDITS.md, stats.json and the
dataset card are written again from what is left. The work is done by `ltx_face_restore.release.remove_clips`.
"""

import argparse
from pathlib import Path

from ltx_face_restore.release import remove_clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release", type=Path)
    parser.add_argument("removals", type=Path)
    parser.add_argument("--repo-id", help="Hugging Face dataset repo, for the download commands in the card")
    args = parser.parse_args()
    files = remove_clips(args.release, args.removals, args.repo_id)
    print(f"removed {len(files)} files; list in {args.release / 'logs' / 'removed-files.txt'}")  # noqa: T201


if __name__ == "__main__":
    main()
