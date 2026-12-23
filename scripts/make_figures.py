"""Build the README figures from a training run.

Makes three files in OUT:

    demo.gif                 before and after, two test clips side by side, 10 fps
    test-comparison.jpg      one frame per test clip: degraded, Lightricks Restore, ours, original
    validation-progress.jpg  validation samples before training and at a later step

Inputs are the run folder as train_on_gpu.sh uploads it (eval/videos and samples)
and the dataset release, for the validation clips. Example:

    uv run --with pillow python scripts/make_figures.py \\
        --run v0.2/face_restore_ic_lora --pairs release/pairs --out docs/images \\
        --font "$(fc-match -f '%{file}' 'Ubuntu Sans')"

Every eval video is three 512 px squares wide: degraded, restored, original.
Every validation sample is two squares wide: reference, restored.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEMO_CLIPS = ["3nJexBvb5UY_f7424_w0", "7UQMqOkGD8M_f3056_w0"]
COMPARE_CLIPS = ["3nJexBvb5UY_f7424_w0", "7UQMqOkGD8M_f3056_w0", "3nJexBvb5UY_f6372_w0"]
VALIDATION_SAMPLES = {1: "1rxyrZUtm_g_f1276_w0", 4: "1rxyrZUtm_g_f2956_w0"}
SIZE = 512


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames in {path}")
    return frames


def square(frame: np.ndarray, index: int) -> np.ndarray:
    return frame[:, index * SIZE : (index + 1) * SIZE]


def add_header(img: np.ndarray, labels: list[str], font: ImageFont.ImageFont, bar: int) -> Image.Image:
    """Put a black bar with one label per equal column above a BGR image."""
    src = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    out = Image.new("RGB", (src.width, src.height + bar), "black")
    out.paste(src, (0, bar))
    draw = ImageDraw.Draw(out)
    col = src.width / len(labels)
    for i, text in enumerate(labels):
        draw.text((round(i * col) + 10, bar // 2), text, fill="white", font=font, anchor="lm")
    return out


def demo(run: Path, out: Path, font: ImageFont.ImageFont) -> None:
    panel = 240
    clips = [read_frames(run / "eval/videos/ours-step3000" / f"{c}.mp4") for c in DEMO_CLIPS]
    n = min(len(c) for c in clips)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            tiles = []
            for frames in clips:
                for k in (0, 1):
                    tiles.append(cv2.resize(square(frames[i], k), (panel, panel), interpolation=cv2.INTER_AREA))
            row = np.hstack(tiles)
            add_header(row, ["Before", "After"] * len(clips), font, 24).save(f"{tmp}/{i:03d}.png")
        palette = "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
        pattern = f"{tmp}/%03d.png"
        command = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", pattern, "-filter_complex", palette]
        subprocess.run([*command, str(out / "demo.gif")], check=True)
    print("demo.gif", n, "frames")  # noqa: T201


def middle(path: Path) -> np.ndarray:
    frames = read_frames(path)
    return frames[len(frames) // 2]


def comparison(run: Path, out: Path, font: ImageFont.ImageFont) -> None:
    rows = []
    for clip in COMPARE_CLIPS:
        ours = middle(run / "eval/videos/ours-step3000" / f"{clip}.mp4")
        restore = middle(run / "eval/videos/lightricks-restore" / f"{clip}.mp4")
        tiles = [square(ours, 0), square(restore, 1), square(ours, 1), square(ours, 2)]
        rows.append(np.hstack([cv2.resize(t[64:448, 64:448], (300, 300)) for t in tiles]))
    labels = ["Degraded input", "Lightricks Restore", "Ours", "Original"]
    add_header(np.vstack(rows), labels, font, 36).save(out / "test-comparison.jpg", quality=90)
    print("test-comparison.jpg", len(rows), "rows")  # noqa: T201


def validation(run: Path, pairs: Path, out: Path, font: ImageFont.ImageFont, step: int) -> None:
    rows = []
    for index, clip in VALIDATION_SAMPLES.items():
        reference = middle(pairs / "val/reference" / f"{clip}_d0.mp4")
        clean = middle(pairs / "val/clean" / f"{clip}.mp4")
        before = middle(run / "samples" / f"step_000000_{index}.mp4")
        after = middle(run / "samples" / f"step_{step:06d}_{index}.mp4")
        tiles = [reference, square(before, 1), square(after, 1), clean]
        rows.append(np.hstack([cv2.resize(t, (SIZE, SIZE))[96:416, 96:416] for t in tiles]))
    labels = ["Degraded input", "Step 0 (before training)", f"Step {step}", "Original"]
    add_header(np.vstack(rows), labels, font, 38).save(out / "validation-progress.jpg", quality=90)
    print("validation-progress.jpg at step", step)  # noqa: T201


def last_step(run: Path) -> int:
    names = [p.name for p in (run / "samples").glob("step_*_1.mp4")]
    return max(int(m.group(1)) for name in names if (m := re.search(r"step_(\d+)_", name)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="the face_restore_ic_lora folder of a run")
    parser.add_argument("--pairs", type=Path, required=True, help="the pairs folder of the dataset release")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", help="a TrueType file; Pillow's own font when left out")
    parser.add_argument("--step", type=int, help="validation step to show; the last one when left out")
    args = parser.parse_args()

    def font(size: int) -> ImageFont.ImageFont:
        if args.font:
            return ImageFont.truetype(args.font, size)
        return ImageFont.load_default(size)

    args.out.mkdir(parents=True, exist_ok=True)
    demo(args.run, args.out, font(18))
    comparison(args.run, args.out, font(18))
    validation(args.run, args.pairs, args.out, font(20), args.step or last_step(args.run))


if __name__ == "__main__":
    main()
