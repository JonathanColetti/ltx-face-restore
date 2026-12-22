"""Paired data tools for training a face restoration IC-LoRA on LTX-2.5."""

from ltx_face_restore.degrade import (
    DegradationParams,
    DegradationRanges,
    degrade_frame,
    degrade_frames,
    sample_params,
)
from ltx_face_restore.pairs import PairsConfig, make_pairs

__all__ = [
    "DegradationParams",
    "DegradationRanges",
    "PairsConfig",
    "degrade_frame",
    "degrade_frames",
    "make_pairs",
    "sample_params",
]
