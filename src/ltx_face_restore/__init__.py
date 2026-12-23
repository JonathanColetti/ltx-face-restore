"""Face restoration IC-LoRA for LTX-2.5: restore whole videos, and build the paired training data."""

from ltx_face_restore.degrade import (
    DegradationParams,
    DegradationRanges,
    degrade_frame,
    degrade_frames,
    sample_params,
)
from ltx_face_restore.pairs import PairsConfig, make_pairs
from ltx_face_restore.restore import RestoreConfig, restore_video

__all__ = [
    "DegradationParams",
    "DegradationRanges",
    "PairsConfig",
    "RestoreConfig",
    "degrade_frame",
    "degrade_frames",
    "make_pairs",
    "restore_video",
    "sample_params",
]
