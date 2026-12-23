"""Restore the held-out test clips with each IC-LoRA and score them against the clean targets.

Runs with the LTX-2 workspace's Python (it needs `ltx_pipelines` and that torch build), after
`uv pip install lpips scikit-image opencv-python-headless` into it, as scripts/train_on_gpu.sh does:

    .venv/bin/python evaluate.py \\
        --pairs data/pairs/test --models models --output eval \\
        --method ours=outputs/face_restore_ic_lora/checkpoints/step_03000/weights.safetensors

Outputs of other restorers, such as a model trained on another dataset, are scored with
`--outputs name=dir`, where dir holds `<clip>.mp4` or a folder of frames `<clip>/` per test clip; that needs no
LTX install. `--include` merges an earlier run's results.jsonl, so all methods land in one table.

Each method runs the distilled LTX-2.5 transformer for one 8-step stage at 512x512, the resolution
the LoRA was trained at, with the degraded clip as the IC-LoRA reference. The `degraded` row scores
the input itself, so every method can be read as a change from doing nothing.

Metrics, per clip and averaged:
    psnr, ssim     pixel fidelity to the clean target (higher is better)
    lpips          perceptual distance, AlexNet (lower is better)
    identity       SFace cosine similarity of the face to the clean target's face (higher is better)
    flicker        mean |frame-to-frame change - target's frame-to-frame change| (lower is better)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

if TYPE_CHECKING:
    from ltx_pipelines.ic_lora import ICLoraPipeline

logger = logging.getLogger("evaluate")

SFACE_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)
YUNET_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"


def fetch(url: str, sha256: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"checksum mismatch for {path}")
    return path


def read_video(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return np.stack(frames)


def read_frames(folder: Path) -> np.ndarray:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths:
        raise FileNotFoundError(f"no frames in {folder}")
    return np.stack([cv2.imread(str(p)) for p in paths])


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    """H.264 yuv420p, which browsers and the Hugging Face file viewer play. OpenCV mp4v only without ffmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        logger.warning("ffmpeg not found, writing %s as mp4v, which browsers do not play", path)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
        for frame in frames:
            writer.write(frame)
        writer.release()
        return
    command = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"]
    command += ["-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, input=np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), check=True)


def cache_dir() -> Path:
    """Where the face models for scoring are kept: outside the output folder, so they are never uploaded."""
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ltx-face-restore" / "eval"


class Scorer:
    def __init__(self, cache: Path, device: torch.device) -> None:
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.detector = cv2.FaceDetectorYN.create(
            str(fetch(YUNET_URL, YUNET_SHA256, cache / "yunet.onnx")), "", (512, 512), 0.6
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(fetch(SFACE_URL, SFACE_SHA256, cache / "sface.onnx")), "")

    def identity(self, output: np.ndarray, target: np.ndarray) -> float | None:
        """Cosine similarity of SFace features, both crops aligned with the target's landmarks."""
        scores = []
        for out_frame, tgt_frame in zip(output[::8], target[::8], strict=True):
            self.detector.setInputSize((tgt_frame.shape[1], tgt_frame.shape[0]))
            faces = self.detector.detect(tgt_frame)[1]
            if faces is None:
                continue
            face = faces[np.argmax(faces[:, 2] * faces[:, 3])]
            out_feature = self.recognizer.feature(self.recognizer.alignCrop(out_frame, face))
            tgt_feature = self.recognizer.feature(self.recognizer.alignCrop(tgt_frame, face))
            scores.append(float(self.recognizer.match(out_feature, tgt_feature, cv2.FaceRecognizerSF_FR_COSINE)))
        return statistics.mean(scores) if scores else None

    def __call__(self, output: np.ndarray, target: np.ndarray) -> dict[str, float | None]:
        frames = min(len(output), len(target))
        output, target = output[:frames], target[:frames]
        mse = np.mean((output.astype(np.float64) - target.astype(np.float64)) ** 2, axis=(1, 2, 3))
        psnr = float(np.mean(10 * np.log10(255.0**2 / np.maximum(mse, 1e-10))))
        ssim = float(
            np.mean([structural_similarity(o, t, channel_axis=2) for o, t in zip(output, target, strict=True)])
        )

        def tensor(frames_bgr: np.ndarray) -> torch.Tensor:
            rgb = torch.from_numpy(frames_bgr[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2)
            return rgb.float() / 127.5 - 1

        with torch.inference_mode():
            distances = [
                self.lpips(tensor(o), tensor(t)).mean().item()
                for o, t in zip(np.array_split(output, 7), np.array_split(target, 7), strict=True)
            ]
        out_change = np.diff(output.astype(np.float32), axis=0)
        tgt_change = np.diff(target.astype(np.float32), axis=0)
        return {
            "psnr": psnr,
            "ssim": ssim,
            "lpips": float(np.mean(distances)),
            "identity": self.identity(output, target),
            "flicker": float(np.mean(np.abs(out_change - tgt_change))),
        }


def build_pipeline(models: Path, lora: Path | None, offload: str) -> ICLoraPipeline:
    # Imported here so scoring --outputs works without the LTX-2 workspace.
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps  # noqa: PLC0415
    from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig  # noqa: PLC0415
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES  # noqa: PLC0415
    from ltx_pipelines.utils.model_paths import ModelPaths  # noqa: PLC0415
    from ltx_pipelines.utils.types import OffloadMode  # noqa: PLC0415

    paths = ModelPaths.from_split(
        transformer_path=str(models / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
        text_encoder_path=str(models / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
        video_vae_path=str(models / "vae/ltx-2.5-video-vae-bf16.safetensors"),
        audio_vae_path=str(models / "vae/ltx-2.5-audio-vae-bf16.safetensors"),
    )
    loras = [LoraPathStrengthAndSDOps(str(lora), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)] if lora else []
    stage = ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES))
    return ICLoraPipeline(
        model_paths=paths,
        spatial_upsampler_path=str(
            models / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        ),
        loras=loras,
        stages=[stage],
        offload_mode=OffloadMode(offload),
    )


def restore(pipeline: ICLoraPipeline, reference: Path, caption: str, seed: int, fps: float) -> np.ndarray:
    with torch.inference_mode():
        result = pipeline(
            prompt=caption,
            seed=seed,
            height=512,
            width=512,
            num_frames=49,
            frame_rate=fps,
            images=[],
            video_conditioning=[(str(reference), 1.0)],
        )
        video = torch.cat([chunk.float().cpu() for chunk in result.video])
    rgb = (video.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    return np.ascontiguousarray(rgb[..., ::-1])


def summarise(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for method in dict.fromkeys(str(r["method"]) for r in rows):
        picked = [r for r in rows if r["method"] == method]
        summary[method] = {"clips": len(picked)}
        for metric in ("psnr", "ssim", "lpips", "identity", "flicker"):
            values = [float(r[metric]) for r in picked if r[metric] is not None]  # type: ignore[arg-type]
            summary[method][metric] = statistics.mean(values) if values else float("nan")
    return summary


def table(summary: dict[str, dict[str, float]]) -> str:
    lines = ["| method | clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | identity ↑ | flicker ↓ |", "|---|---|---|---|---|---|---|"]
    for method, s in summary.items():
        lines.append(
            f"| {method} | {int(s['clips'])} | {s['psnr']:.2f} | {s['ssim']:.4f} | {s['lpips']:.4f} "
            f"| {s['identity']:.4f} | {s['flicker']:.3f} |"
        )
    return "\n".join(lines)


def score_outputs(
    name: str, folder: Path, pairs: list[dict[str, str]], pairs_dir: Path, scorer: Scorer
) -> list[dict[str, object]]:
    """Score another restorer's outputs: folder/<clip>.mp4 or folder/<clip>/ frames for every test clip."""
    rows: list[dict[str, object]] = []
    for index, pair in enumerate(pairs):
        stem = Path(pair["video"]).stem
        source = folder / f"{stem}.mp4"
        output = read_video(source) if source.exists() else read_frames(folder / stem)
        target = read_video(pairs_dir / pair["video"])
        n = min(len(output), len(target))
        scores = scorer(output[:n], target[:n])
        rows.append({"method": name, "clip": pair["video"], **scores})
        logger.info("%s %d/%d %s %s", name, index + 1, len(pairs), pair["video"], scores)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="pairs/test folder with dataset.jsonl")
    parser.add_argument("--models", type=Path, help="LTX-2.5 model folder; needed with --method")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", action="append", default=[], help="name=lora.safetensors; repeatable")
    parser.add_argument(
        "--outputs", action="append", default=[], help="name=dir of precomputed <clip>.mp4 or <clip>/ frames"
    )
    parser.add_argument("--include", type=Path, help="results.jsonl of an earlier run to merge in")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--save-videos", type=int, default=8, help="restored clips to keep per method")
    parser.add_argument(
        "--offload",
        default="cpu",
        help="stream weights from CPU RAM; bf16 22B plus a fused rank-128 LoRA does not fit in 80 GB",
    )
    args = parser.parse_args()
    if args.method and args.models is None:
        parser.error("--method needs --models")

    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(args.output / "evaluate.log"), logging.StreamHandler()],
    )
    pairs = [json.loads(line) for line in (args.pairs / "dataset.jsonl").read_text().splitlines()][: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = Scorer(cache_dir(), device)
    rows: list[dict[str, object]] = []

    for pair in pairs:
        reference, target = read_video(args.pairs / pair["reference_video"]), read_video(args.pairs / pair["video"])
        rows.append({"method": "degraded", "clip": pair["video"], **scorer(reference, target)})

    for spec in args.method:
        name, _, lora = spec.partition("=")
        pipeline = build_pipeline(args.models, Path(lora), args.offload)
        for index, pair in enumerate(pairs):
            started = time.time()
            output = restore(pipeline, args.pairs / pair["reference_video"], pair["caption"], args.seed, args.fps)
            target = read_video(args.pairs / pair["video"])
            scores = scorer(output, target)
            rows.append({"method": name, "clip": pair["video"], "seconds": round(time.time() - started, 1), **scores})
            if index < args.save_videos:
                reference = read_video(args.pairs / pair["reference_video"])
                side_by_side = np.concatenate([reference[: len(output)], output, target[: len(output)]], axis=2)
                write_video(args.output / "videos" / name / Path(pair["video"]).name, side_by_side, args.fps)
            logger.info("%s %d/%d %s %s", name, index + 1, len(pairs), pair["video"], scores)
        del pipeline
        torch.cuda.empty_cache()

    for spec in args.outputs:
        name, _, folder = spec.partition("=")
        rows += score_outputs(name, Path(folder), pairs, args.pairs, scorer)

    if args.include:
        done = {str(r["method"]) for r in rows}
        earlier = [json.loads(line) for line in args.include.read_text().splitlines()]
        rows += [r for r in earlier if r["method"] not in done]

    with (args.output / "results.jsonl").open("w") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    summary = summarise(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output / "summary.md").write_text(table(summary) + "\n")
    logger.info("\n%s", table(summary))


if __name__ == "__main__":
    main()
