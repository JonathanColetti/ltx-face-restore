"""Command line interface: `ltx-face-restore curate`, `make-pairs` and `preview`."""

import argparse
import json
import logging
from collections.abc import Sequence
from itertools import islice
from pathlib import Path

import numpy as np

from ltx_face_restore.curate import CurateConfig, curate
from ltx_face_restore.degrade import degrade_frame, sample_params
from ltx_face_restore.faces import YuNetDetector, ensure_yunet_model
from ltx_face_restore.frames import to_square
from ltx_face_restore.pairs import DEFAULT_CAPTION, PairsConfig, make_pairs
from ltx_face_restore.video import iter_frames, video_fps, write_video

logger = logging.getLogger("ltx_face_restore")


def _add_shape_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", type=int, default=512, help="square output size, divisible by 32")
    parser.add_argument("--num-frames", type=int, default=49, help="frames per clip, 8k + 1")
    parser.add_argument("--fps", type=float, default=25.0, help="frame rate for folders of frames")
    parser.add_argument("--seed", type=int, default=0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ltx-face-restore", description="Data tools for the LTX face restore IC-LoRA")
    commands = parser.add_subparsers(dest="command", required=True)

    cur = commands.add_parser("curate", help="cut clean, license-checked face clips from source videos")
    cur.add_argument("sources_dir", type=Path, help="videos with yt-dlp .info.json sidecars")
    cur.add_argument("output_dir", type=Path)
    cur.add_argument("--license", help="license for every video in the folder, e.g. for your own recordings")
    cur.add_argument("--min-sharpness", type=float, default=100.0, help="Laplacian variance of the face")
    cur.add_argument("--max-clips-per-source", type=int, default=3)
    cur.add_argument("--detector-model", type=Path, help="YuNet .onnx; downloaded to the cache when omitted")
    cur.add_argument("--size", type=int, default=512, help="square clip size; smaller face crops are skipped")
    cur.add_argument("--num-frames", type=int, default=49, help="frames per clip")

    pairs = commands.add_parser("make-pairs", help="build a (degraded, clean) IC-LoRA dataset")
    pairs.add_argument("input_dir", type=Path, help="folder of clean face clips: videos or folders of frames")
    pairs.add_argument("output_dir", type=Path)
    pairs.add_argument("--copies", type=int, default=1, help="degraded versions of each window")
    pairs.add_argument("--caption", default=DEFAULT_CAPTION, help="caption for every pair")
    pairs.add_argument("--captions", type=Path, help="JSON mapping clip names to captions, overrides --caption")
    pairs.add_argument("--workers", type=int, default=1, help="processes; results do not depend on this")
    _add_shape_args(pairs)

    preview = commands.add_parser("preview", help="write a side-by-side clean | degraded video of one clip")
    preview.add_argument("clip", type=Path, help="a video or a folder of frames")
    preview.add_argument("output", type=Path, help="output .mp4")
    _add_shape_args(preview)
    return parser


def _curate(args: argparse.Namespace) -> None:
    config = CurateConfig(
        size=args.size,
        num_frames=args.num_frames,
        min_sharpness=args.min_sharpness,
        max_clips_per_source=args.max_clips_per_source,
    )
    detector = YuNetDetector(ensure_yunet_model(args.detector_model))
    count = curate(args.sources_dir, args.output_dir, detector, config, license_override=args.license)
    logger.info("wrote %d clips to %s", count, args.output_dir / "clips")


def _make_pairs(args: argparse.Namespace) -> None:
    captions = json.loads(args.captions.read_text()) if args.captions else {}
    config = PairsConfig(
        size=args.size,
        num_frames=args.num_frames,
        copies=args.copies,
        seed=args.seed,
        fps=args.fps,
        caption=args.caption,
        captions=captions,
    )
    count = make_pairs(args.input_dir, args.output_dir, config, workers=args.workers)
    logger.info("wrote %d pairs to %s", count, args.output_dir / "dataset.jsonl")


def _preview(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    params = sample_params(rng)
    frames = [to_square(f, args.size) for f in islice(iter_frames(args.clip), args.num_frames)]
    if not frames:
        raise ValueError(f"no frames read from {args.clip}")
    side_by_side = (np.hstack([f, degrade_frame(f, params, rng)]) for f in frames)
    fps = (video_fps(args.clip) if args.clip.is_file() else None) or args.fps
    write_video(args.output, side_by_side, fps, crf=params.crf)
    logger.info("wrote %s with %s", args.output, params)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_parser().parse_args(argv)
    commands = {"curate": _curate, "make-pairs": _make_pairs, "preview": _preview}
    commands[args.command](args)


if __name__ == "__main__":
    main()
