"""Helpers for scripts/run_restore_check.sh, which tests `ltx-face-restore restore` on whole videos.

build     place held-out test clips in 1280x720 frames, each played forwards then backwards so a shot spans
          three 49-frame windows, with a cut between shots. Writes degraded.mp4, clean.mp4, meta.json and a
          pairs subset for evaluate.py. With --shrink 2 the degraded video is written at half size, for --scale.
          With --per-shot 2 each shot shows two clips side by side, two faces to restore at once.
extract   cut the first 49 frames of each placed clip back out of a restored video, for evaluate.py --outputs.
enlarge   resize a video by a factor with Lanczos, the way `restore --scale` enlarges the frame.
finevideo pick the first talking-face video in a FineVideo shard and trim it (--faces 2: two faces on screen).
stack     put two videos side by side.
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ltx_face_restore.faces import YuNetDetector, ensure_yunet_model
from ltx_face_restore.frames import Frame
from ltx_face_restore.video import iter_frames, video_fps, write_video

WIDTH, HEIGHT, SIZE, FRAMES = 1280, 720, 512, 49
X0, Y0 = (WIDTH - SIZE) // 2, (HEIGHT - SIZE) // 2
GAP = 64  # between two clips shown side by side


def positions(count: int) -> list[tuple[int, int]]:
    """Top left corners of `count` clips (1 or 2) placed side by side in the middle of the frame."""
    if count == 1:
        return [(X0, Y0)]
    if count == 2:
        left = (WIDTH - 2 * SIZE - GAP) // 2
        return [(left, Y0), (left + SIZE + GAP, Y0)]
    raise ValueError(f"place 1 or 2 clips per shot, not {count}")


def backdrop(frame: Frame) -> Frame:
    """A blurred, darkened copy of the clip filling the frame, so the placed clip sits in a plausible scene."""
    big = cv2.resize(frame, (WIDTH, WIDTH), interpolation=cv2.INTER_LINEAR)[(WIDTH - HEIGHT) // 2 :][:HEIGHT]
    return np.asarray(cv2.GaussianBlur(big, (0, 0), 25) * 0.6, dtype=np.uint8)


def place(clips: list[list[Frame]]) -> list[Frame]:
    """One shot: the clips side by side over a backdrop of the first, played forwards then backwards (97 frames)."""
    played = [clip + clip[-2::-1] for clip in clips]
    out = []
    for frames in zip(*played, strict=True):
        canvas = backdrop(frames[0])
        for frame, (x, y) in zip(frames, positions(len(frames)), strict=True):
            canvas[y : y + SIZE, x : x + SIZE] = frame
        out.append(canvas)
    return out


def build(args: argparse.Namespace) -> None:
    pairs = [json.loads(line) for line in (args.pairs / "dataset.jsonl").read_text().splitlines()]
    picked, sources = [], set()
    for pair in pairs:
        match = re.match(r"^(.*)_f\d+_w\d+$", Path(pair["video"]).stem)
        source = match.group(1) if match else pair["video"]
        if source not in sources and source not in args.exclude:
            picked.append(pair)
            sources.add(source)
        if len(picked) == args.clips:
            break
    args.out.mkdir(parents=True, exist_ok=True)
    degraded: list[Frame] = []
    clean: list[Frame] = []
    meta = []
    for first in range(0, len(picked) - args.per_shot + 1, args.per_shot):
        shot = picked[first : first + args.per_shot]
        start = len(degraded)
        degraded += place([list(iter_frames(args.pairs / p["reference_video"]))[:FRAMES] for p in shot])
        clean += place([list(iter_frames(args.pairs / p["video"]))[:FRAMES] for p in shot])
        for pair, (x, y) in zip(shot, positions(len(shot)), strict=True):
            meta.append({"clip": pair["video"], "start": start, "end": len(degraded), "x": x, "y": y, "size": SIZE})
    if args.shrink != 1:
        small = (int(WIDTH / args.shrink) // 2 * 2, int(HEIGHT / args.shrink) // 2 * 2)
        degraded = [np.asarray(cv2.resize(f, small, interpolation=cv2.INTER_AREA), dtype=np.uint8) for f in degraded]
    write_video(args.out / "degraded.mp4", degraded, args.fps, crf=4)
    write_video(args.out / "clean.mp4", clean, args.fps, crf=4)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    subset = args.out / "subset"
    subset.mkdir(exist_ok=True)
    for folder in ("clean", "reference"):
        link = subset / folder
        if not link.exists():
            link.symlink_to((args.pairs / folder).resolve())
    (subset / "dataset.jsonl").write_text("".join(json.dumps(p) + "\n" for p in picked))
    cuts = sorted({m["start"] for m in meta} - {0})
    print(f"{len(meta)} clips, {len(degraded)} frames, cuts expected at {cuts}")  # noqa: T201


def extract(args: argparse.Namespace) -> None:
    meta = json.loads(args.meta.read_text())
    frames = list(iter_frames(args.video))
    args.out.mkdir(parents=True, exist_ok=True)
    for shot in meta:
        x, y, size = shot["x"], shot["y"], shot["size"]
        region = [f[y : y + size, x : x + size] for f in frames[shot["start"] : shot["start"] + FRAMES]]
        write_video(args.out / Path(shot["clip"]).name, region, args.fps, crf=4)


def enlarge(args: argparse.Namespace) -> None:
    first = next(iter_frames(args.video))
    size = (int(first.shape[1] * args.factor) // 2 * 2, int(first.shape[0] * args.factor) // 2 * 2)
    frames = (
        np.asarray(cv2.resize(f, size, interpolation=cv2.INTER_LANCZOS4), dtype=np.uint8)
        for f in iter_frames(args.video)
    )
    write_video(args.out, frames, video_fps(args.video) or 25.0, crf=4)


def finevideo(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq  # noqa: PLC0415 - only needed here

    detector = YuNetDetector(ensure_yunet_model())
    table = pq.read_table(args.shard)
    binary = [n for n, t in zip(table.column_names, table.schema.types, strict=True) if "binary" in str(t)]
    if not binary:
        raise SystemExit(f"no video column in {table.column_names}")
    args.out.mkdir(parents=True, exist_ok=True)
    for index in range(table.num_rows):
        row = table.slice(index, 1).to_pylist()[0]
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video.mp4"
            video.write_bytes(row[binary[0]])
            fps = video_fps(video) or 25.0
            frames = []
            for i, frame in enumerate(iter_frames(video)):
                if i >= int(fps * args.seconds):
                    break
                frames.append(frame)
            samples = frames[:: max(1, int(fps / 2))]
            faces = [detector.detect(f) for f in samples]
            wanted = [sum(box.side >= args.min_face for box in f) == args.faces for f in faces]
            if not frames or sum(wanted) < 0.9 * len(samples):
                continue
            write_video(args.out / "input.mp4", frames, fps, crf=4)
            metadata = {k: v for k, v in row.items() if k not in binary}
            (args.out / "source.json").write_text(json.dumps(metadata, indent=2, default=str))
            print(f"row {index}: {len(frames)} frames at {fps} fps, {frames[0].shape[1]}x{frames[0].shape[0]}")  # noqa: T201
            return
    raise SystemExit("no talking-face video found in this shard")


def stack(args: argparse.Namespace) -> None:
    pairs = zip(iter_frames(args.left), iter_frames(args.right), strict=False)
    write_video(args.out, (np.hstack([a, b]) for a, b in pairs), video_fps(args.left) or 25.0, crf=16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("--pairs", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--clips", type=int, default=4)
    b.add_argument("--fps", type=float, default=25.0)
    b.add_argument("--shrink", type=float, default=1.0, help="write degraded.mp4 this many times smaller")
    b.add_argument("--exclude", nargs="*", default=[], help="source video ids to leave out")
    b.add_argument("--per-shot", type=int, choices=[1, 2], default=1, help="clips shown side by side in each shot")
    e = commands.add_parser("extract")
    e.add_argument("--video", type=Path, required=True)
    e.add_argument("--meta", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--fps", type=float, default=25.0)
    g = commands.add_parser("enlarge")
    g.add_argument("video", type=Path)
    g.add_argument("factor", type=float)
    g.add_argument("out", type=Path)
    f = commands.add_parser("finevideo")
    f.add_argument("--shard", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--seconds", type=float, default=8.0)
    f.add_argument("--min-face", type=float, default=60.0, help="smallest face side in pixels")
    f.add_argument("--faces", type=int, default=1, help="faces of at least --min-face on screen")
    s = commands.add_parser("stack")
    s.add_argument("left", type=Path)
    s.add_argument("right", type=Path)
    s.add_argument("out", type=Path)
    args = parser.parse_args()
    {"build": build, "extract": extract, "enlarge": enlarge, "finevideo": finevideo, "stack": stack}[args.command](args)


if __name__ == "__main__":
    main()
