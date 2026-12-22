"""Build an LTX-2 IC-LoRA dataset of (degraded reference, clean target) face clips.

Each clean clip is cropped square, resized, and cut into fixed-length windows. Every
window becomes a clean target clip plus `copies` degraded reference clips:

    <output>/clean/<clip>_w<i>.mp4
    <output>/reference/<clip>_w<i>_d<k>.mp4
    <output>/dataset.jsonl        {"video", "reference_video", "caption"} per pair
    <output>/degradations.jsonl   the parameters used for each reference clip

`dataset.jsonl` uses the columns the LTX-2 trainer's `scripts/preprocess.py` reads.
"""

import json
import logging
from collections.abc import Mapping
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


def make_pairs(input_dir: Path, output_dir: Path, config: PairsConfig) -> int:
    """Write the dataset described in the module docstring. Returns the number of pairs."""
    clips = find_clips(input_dir)
    if not clips:
        raise FileNotFoundError(f"no videos or frame folders found in {input_dir}")

    rng = np.random.default_rng(config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = 0
    with (
        (output_dir / "dataset.jsonl").open("w") as dataset,
        (output_dir / "degradations.jsonl").open("w") as log,
    ):
        for clip in clips:
            fps = (video_fps(clip) if clip.is_file() else None) or config.fps
            caption = config.captions.get(clip.name, config.caption)
            frames = (to_square(frame, config.size) for frame in iter_frames(clip))
            clip_windows = 0
            for index, window in enumerate(windows(frames, config.num_frames)):
                name = f"{clip.stem}_w{index}"
                target = output_dir / "clean" / f"{name}.mp4"
                write_video(target, window, fps, crf=config.target_crf)
                for copy in range(config.copies):
                    params = sample_params(rng, config.ranges)
                    reference = output_dir / "reference" / f"{name}_d{copy}.mp4"
                    write_video(reference, degrade_frames(window, params, rng), fps, crf=params.crf)
                    row = {
                        "video": str(target.resolve()),
                        "reference_video": str(reference.resolve()),
                        "caption": caption,
                    }
                    dataset.write(json.dumps(row) + "\n")
                    log.write(json.dumps({"reference_video": row["reference_video"], **params.to_dict()}) + "\n")
                    pairs += 1
                clip_windows += 1
            if clip_windows:
                logger.info("%s: %d windows x %d copies", clip.name, clip_windows, config.copies)
            else:
                logger.warning("%s: skipped, shorter than %d frames", clip.name, config.num_frames)
    return pairs
