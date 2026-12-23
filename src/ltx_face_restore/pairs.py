"""Build an LTX-2 IC-LoRA dataset of (degraded reference, clean target) face clips.

Each clean clip is cropped square, resized, and cut into fixed-length windows. Every
window becomes a clean target clip plus `copies` degraded reference clips:

    <output>/clean/<clip>_w<i>.mp4
    <output>/reference/<clip>_w<i>_d<k>.mp4
    <output>/dataset.jsonl        {"video", "reference_video", "caption"} per pair, paths relative to <output>
    <output>/degradations.jsonl   the parameters used for each reference clip

`dataset.jsonl` uses the columns the LTX-2 trainer's `scripts/preprocess.py` reads.
"""

import json
import logging
import multiprocessing
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ltx_face_restore.degrade import DegradationRanges, degrade_frames, sample_params
from ltx_face_restore.frames import to_square, windows
from ltx_face_restore.video import find_clips, iter_frames, video_fps, write_video

logger = logging.getLogger(__name__)

DEFAULT_CAPTION = (
    "A close-up video of a person's face, restored to sharp, natural, high quality detail "
    "with clean skin texture, clear eyes and teeth, keeping the same identity, expression and motion."
)


@dataclass(frozen=True)
class PairsConfig:
    size: int = 512
    num_frames: int = 49
    copies: int = 1
    seed: int = 0
    fps: float = 25.0
    target_crf: int = 12
    caption: str = DEFAULT_CAPTION
    captions: Mapping[str, str] = field(default_factory=dict)
    ranges: DegradationRanges = field(default_factory=DegradationRanges)

    def __post_init__(self) -> None:
        if self.size % 32:
            raise ValueError(f"LTX needs sizes divisible by 32, got {self.size}")
        if self.num_frames % 8 != 1:
            raise ValueError(f"LTX needs a frame count of 8k + 1, got {self.num_frames}")
        if self.copies < 1:
            raise ValueError(f"copies must be at least 1, got {self.copies}")


def _pairs_for_clip(
    clip: Path, index: int, output_dir: Path, config: PairsConfig
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Pairs for one clip. Its random stream is seeded by (seed, clip index), so results do not depend on workers."""
    rng = np.random.default_rng([config.seed, index])
    fps = (video_fps(clip) if clip.is_file() else None) or config.fps
    caption = config.captions.get(clip.name, config.caption)
    frames = (to_square(frame, config.size) for frame in iter_frames(clip))
    rows: list[dict[str, str]] = []
    params_log: list[dict[str, object]] = []
    for window_index, window in enumerate(windows(frames, config.num_frames)):
        name = f"{clip.stem}_w{window_index}"
        target = Path("clean") / f"{name}.mp4"
        write_video(output_dir / target, window, fps, crf=config.target_crf)
        for copy in range(config.copies):
            params = sample_params(rng, config.ranges)
            reference = Path("reference") / f"{name}_d{copy}.mp4"
            write_video(output_dir / reference, degrade_frames(window, params, rng), fps, crf=params.crf)
            rows.append({"video": str(target), "reference_video": str(reference), "caption": caption})
            params_log.append({"reference_video": str(reference), **params.to_dict()})
    if not rows:
        logger.warning("%s: skipped, shorter than %d frames", clip.name, config.num_frames)
    return rows, params_log


def make_pairs(input_dir: Path, output_dir: Path, config: PairsConfig, workers: int = 1) -> int:
    """Write the dataset described in the module docstring. Returns the number of pairs.

    Paths in `dataset.jsonl` are relative to `output_dir`, which the trainer resolves from the file's folder.
    """
    clips = find_clips(input_dir)
    if not clips:
        raise FileNotFoundError(f"no videos or frame folders found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(clip, index, output_dir, config) for index, clip in enumerate(clips)]
    if workers > 1:
        # spawn, not fork: OpenCV starts threads, and forking a threaded process can deadlock the workers.
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_pairs_for_clip, *zip(*jobs, strict=True), chunksize=4))
    else:
        results = [_pairs_for_clip(*job) for job in jobs]
    pairs = 0
    with (
        (output_dir / "dataset.jsonl").open("w") as dataset,
        (output_dir / "degradations.jsonl").open("w") as log,
    ):
        for rows, params_log in results:
            dataset.writelines(json.dumps(row) + "\n" for row in rows)
            log.writelines(json.dumps(entry) + "\n" for entry in params_log)
            pairs += len(rows)
    logger.info("%d pairs from %d clips", pairs, len(clips))
    return pairs
