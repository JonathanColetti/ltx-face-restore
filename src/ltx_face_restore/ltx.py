"""The LTX-2.5 IC-LoRA as a `Restorer`. Needs the Lightricks LTX-2 packages and their torch build.

Same settings as scripts/evaluate.py, which produced the published scores: the distilled transformer, one
8-step stage at 512x512, the LoRA at strength 1 and the degraded crops as the IC-LoRA reference.
"""

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ltx_face_restore.frames import Frame
from ltx_face_restore.pairs import DEFAULT_CAPTION
from ltx_face_restore.video import write_video

TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
logger = logging.getLogger(__name__)

UPSAMPLER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"


def missing_models(models: Path) -> list[str]:
    return [
        name for name in (TRANSFORMER, TEXT_ENCODER, VIDEO_VAE, AUDIO_VAE, UPSAMPLER) if not (models / name).exists()
    ]


@dataclass(frozen=True)
class LTXSettings:
    caption: str = DEFAULT_CAPTION
    seed: int = 0
    fps: float = 25.0
    offload: str = "cpu"
    size: int = 512
    quantization: str | None = None  # an ltx-pipelines --quantization value, e.g. fp8-cast


class LTXRestorer:
    """Restores windows of 512x512 BGR crops. The pipeline is built once and reused for every window."""

    def __init__(self, models: Path, lora: Path, settings: LTXSettings | None = None) -> None:
        self.settings = settings or LTXSettings()
        missing = missing_models(models)
        if missing:
            raise FileNotFoundError(f"missing LTX-2.5 files in {models}: {', '.join(missing)}")
        if not lora.exists():
            raise FileNotFoundError(f"LoRA not found: {lora}")
        try:
            import torch  # noqa: PLC0415
            from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps  # noqa: PLC0415
            from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig  # noqa: PLC0415
            from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES  # noqa: PLC0415
            from ltx_pipelines.utils.model_paths import ModelPaths  # noqa: PLC0415
            from ltx_pipelines.utils.quantization_factory import QuantizationKind  # noqa: PLC0415
            from ltx_pipelines.utils.types import OffloadMode  # noqa: PLC0415
        except ImportError as error:
            raise ImportError(
                "restoring needs the Lightricks LTX-2 packages: install ltx-face-restore into the LTX-2 "
                "environment (see the README)"
            ) from error

        self._torch: Any = torch
        self._pipeline: Any = ICLoraPipeline(
            model_paths=ModelPaths.from_split(
                transformer_path=str(models / TRANSFORMER),
                text_encoder_path=str(models / TEXT_ENCODER),
                video_vae_path=str(models / VIDEO_VAE),
                audio_vae_path=str(models / AUDIO_VAE),
            ),
            spatial_upsampler_path=str(models / UPSAMPLER),
            loras=[LoraPathStrengthAndSDOps(str(lora), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
            stages=[ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES))],
            offload_mode=OffloadMode(self.settings.offload),
            quantization=(
                QuantizationKind(self.settings.quantization).to_policy(checkpoint_path=str(models / TRANSFORMER))
                if self.settings.quantization
                else None
            ),
        )

    def __call__(self, frames: list[Frame]) -> list[Frame]:
        torch, settings = self._torch, self.settings
        started = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.mp4"
            write_video(reference, frames, settings.fps, crf=4)  # near lossless: the damage is already in the frames
            with torch.inference_mode():
                result = self._pipeline(
                    prompt=settings.caption,
                    seed=settings.seed,
                    height=settings.size,
                    width=settings.size,
                    num_frames=len(frames),
                    frame_rate=settings.fps,
                    images=[],
                    video_conditioning=[(str(reference), 1.0)],
                )
                video = torch.cat([chunk.float().cpu() for chunk in result.video])
        rgb = (video.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        logger.info("restored %d frames in %.0f s", len(frames), time.monotonic() - started)
        return [np.ascontiguousarray(frame[..., ::-1]) for frame in rgb]
