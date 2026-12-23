"""Score how much each curated clip looks like a photo of a real person, with zero-shot CLIP.

YuNet also finds faces in cartoons, anime, game footage and posters. This scores the middle frame of every clip
against a few text prompts and writes the probability of the first, "a photo of a real person", which
`finalize_dataset.py` filters on. A child prompt is among the alternatives, so apparent minors score low and are
left out of the dataset too. It also writes the frame's colourfulness (Hasler and Suesstrunk, 2003), near 0
for black and white footage, which the LoRA is not meant for. Runs on CPU in a few minutes:

    uv run --no-project --with open_clip_torch --with opencv-python-headless \\
        --with torch --index https://download.pytorch.org/whl/cpu python scripts/score_realness.py data/build

Writes `realness.jsonl` (one row per clip, cached across runs) and `realness_config.json` (model and prompts).
"""

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

MODEL = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"  # MIT-licensed weights
SCORE_VERSION = 2  # bump when the per-clip record changes, to rescore cached clips
PROMPTS = (
    "a photo of a real person",
    "an anime or cartoon drawing",
    "a video game screenshot",
    "a painting or illustration",
    "a 3D render",
    "a printed poster or photo on a wall",
    "a photo of a baby or young child",
)


def middle_frame(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"cannot read {path}")
    return np.asarray(frame)


def colourfulness(frame: np.ndarray) -> float:
    """Hasler and Suesstrunk's colourfulness metric: about 0 for greyscale, 15 or more for ordinary colour."""
    blue, green, red = (frame[..., i].astype(np.float64) for i in range(3))
    rg, yb = red - green, (red + green) / 2 - blue
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path, help="output folder of build_dataset.py")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    with torch.inference_mode():
        text = model.encode_text(tokenizer(list(PROMPTS)))
        text = text / text.norm(dim=-1, keepdim=True)

    config = {
        "version": SCORE_VERSION,
        "model": MODEL,
        "pretrained": PRETRAINED,
        "prompts": PROMPTS,
        "frame": "middle",
        "open_clip": version("open_clip_torch"),
        "torch": torch.__version__,
    }
    config_path = args.build / "realness_config.json"
    cache_path = args.build / "realness.jsonl"
    previous = json.loads(config_path.read_text()) if config_path.exists() else {}
    if previous.get("prompts") != list(PROMPTS) or previous.get("version") != SCORE_VERSION:
        cache_path.unlink(missing_ok=True)
    config_path.write_text(json.dumps(config, indent=2))

    done = set()
    if cache_path.exists():
        done = {json.loads(line)["clip"] for line in cache_path.read_text().splitlines()}
    clips = [json.loads(line)["clip"] for line in (args.build / "curated" / "manifest.jsonl").read_text().splitlines()]
    todo = [c for c in clips if c not in done]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("score_realness").info("%d cached, %d to score", len(done), len(todo))

    with cache_path.open("a") as out:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            frames = [middle_frame(args.build / "curated" / c) for c in batch]
            images = torch.stack([preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames])
            with torch.inference_mode():
                features = model.encode_image(images)
                features = features / features.norm(dim=-1, keepdim=True)
                probs = (100 * features @ text.T).softmax(dim=-1)
            for clip, frame, row in zip(batch, frames, probs.tolist(), strict=True):
                scores = dict(zip(PROMPTS, row, strict=True))
                record = {"clip": clip, "real": row[0], "colourfulness": colourfulness(frame), "scores": scores}
                out.write(json.dumps(record) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
