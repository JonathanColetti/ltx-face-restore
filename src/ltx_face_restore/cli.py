"""Command line interface: `ltx-face-restore restore`, `curate`, `make-pairs` and `preview`."""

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
from ltx_face_restore.restore import RestoreConfig, restore_video
from ltx_face_restore.video import iter_frames, video_fps, write_video

logger = logging.getLogger("ltx_face_restore")


def _scale(value: str) -> float | None:
    """--scale: a factor above 0, or auto (None) to pick it from the face size."""
    if value == "auto":
        return None
    try:
        scale = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or auto, got {value!r}") from None
    if not scale > 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {value}")
    return scale


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return number


def _ratio(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number from 0 to 1, got {value!r}") from None
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"must be from 0 to 1, got {value}")
    return number


def _add_shape_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", type=int, default=512, help="square output size, divisible by 32")
    parser.add_argument("--num-frames", type=int, default=49, help="frames per clip, 8k + 1")
    parser.add_argument("--fps", type=float, default=25.0, help="frame rate for folders of frames")
    parser.add_argument("--seed", type=int, default=0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ltx-face-restore",
        description="Restore faces in video, and the data tools for the LTX face restore IC-LoRA",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    res = commands.add_parser("restore", help="restore the face in a whole video with the LoRA")
    res.add_argument("input", type=Path, help="any video with a face in it")
    res.add_argument("output", type=Path, help="output .mp4, with the input audio")
    res.add_argument("--models", type=Path, help="folder with the LTX-2.5 files, laid out as in Lightricks/LTX-2.5")
    res.add_argument("--lora", type=Path, help="ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors")
    res.add_argument("--show-crops", action="store_true", help="draw the face crops instead of restoring (no GPU)")
    res.add_argument("--seed", type=int, default=0)
    res.add_argument("--overlap", type=int, default=8, help="frames shared by consecutive 49-frame windows")
    res.add_argument("--crop-scale", type=float, default=2.0, help="crop side as a multiple of the face size")
    res.add_argument(
        "--scale",
        type=_scale,
        default=1.0,
        help="enlarge the output, e.g. 2; auto brings the face up to the 512 px the model works at (at most 4x)",
    )
    res.add_argument("--max-faces", type=_positive_int, default=4, help="most faces restored per shot, largest first")
    res.add_argument(
        "--min-face-ratio",
        type=_ratio,
        default=0.4,
        help="skip faces whose crop is smaller than this share of the largest face's (0 to 1)",
    )
    res.add_argument("--offload", default="cpu", help="LTX offload mode; cpu is what was tested")
    res.add_argument(
        "--quantization",
        help="LTX quantization for smaller GPUs, e.g. fp8-cast (the bf16 files are cast while loading)",
    )
    res.add_argument("--caption", default=DEFAULT_CAPTION, help="prompt; the training caption by default")
    res.add_argument("--detector-model", type=Path, help="YuNet .onnx; downloaded to the cache when omitted")

    cur = commands.add_parser("curate", help="cut clean, license-checked face clips from source videos")
    cur.add_argument("sources_dir", type=Path, help="videos with yt-dlp .info.json sidecars")
    cur.add_argument("output_dir", type=Path)
    cur.add_argument("--license", help="license for every video in the folder, e.g. for your own recordings")
    cur.add_argument("--min-sharpness", type=float, default=60.0, help="Laplacian variance of the face at 256 px")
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


def _restore(args: argparse.Namespace) -> None:
    if not args.show_crops and (args.models is None or args.lora is None):
        raise SystemExit("restore needs --models and --lora (or --show-crops to preview the crops)")
    config = RestoreConfig(
        overlap=args.overlap,
        crop_scale=args.crop_scale,
        scale=args.scale,
        max_faces=args.max_faces,
        min_face_ratio=args.min_face_ratio,
    )
    detector = YuNetDetector(ensure_yunet_model(args.detector_model))
    restorer = None
    if not args.show_crops:
        from ltx_face_restore.ltx import LTXRestorer, LTXSettings  # noqa: PLC0415 - needs the LTX-2 packages

        settings = LTXSettings(
            caption=args.caption,
            seed=args.seed,
            fps=video_fps(args.input) or 25.0,
            offload=args.offload,
            quantization=args.quantization,
        )
        restorer = LTXRestorer(args.models, args.lora, settings)
    shots = restore_video(args.input, args.output, detector, restorer, config)
    restored = sum(s.end - s.start for s in shots if s.faces)
    faces = max((len(s.faces) for s in shots), default=0)
    total = shots[-1].end
    logger.info(
        "wrote %s: %d of %d frames have a restored face, up to %d per shot", args.output, restored, total, faces
    )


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
    commands = {"restore": _restore, "curate": _curate, "make-pairs": _make_pairs, "preview": _preview}
    commands[args.command](args)


if __name__ == "__main__":
    main()
