<h1 align="center">LTX Face Restore</h1>

<p align="center">
  An IC-LoRA for <a href="https://github.com/Lightricks/LTX-2">LTX-2.5</a> that turns blurry, compressed or
  garbled face video into clean, detailed faces, keeping the same identity, expression and motion.
</p>

<p align="center">
  <a href="https://github.com/JonathanColetti/ltx-face-restore/actions/workflows/ci.yml"><img src="https://github.com/JonathanColetti/ltx-face-restore/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+">
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <img src="https://img.shields.io/badge/LTX--2.5-IC--LoRA-purple.svg" alt="LTX-2.5 IC-LoRA">
</p>

> [!NOTE]
> **Work in progress.** The data pipeline and training config are ready and tested. No weights have been
> trained yet. Before and after results, weights and a ComfyUI workflow will land here after the first run.

## Why

Lightricks ships general purpose IC-LoRAs for LTX-2.5 (Detailer, Refine Details, Spatial Upscaler), but none
made for faces, which is where viewers notice artifacts first. Video face restoration research exists
([DicFace](https://github.com/fudan-generative-vision/DicFace), [PGTFormer](https://github.com/kepengxu/PGTFormer)),
but none of it is packaged as an LTX IC-LoRA that drops into an existing LTX workflow.

## How it works

IC-LoRA (in-context LoRA) learns a video-to-video mapping from pairs: a **reference** clip the model conditions
on, and the **target** clip it should produce. Here the reference is a degraded face clip and the target is the
clean original.

```mermaid
flowchart LR
    A[Clean face clips] --> B[Square crop, 512x512,<br/>49-frame windows]
    B --> C[Clean target clips]
    B --> D[Degrade once per clip:<br/>blur, resize, noise, JPEG, H.264]
    D --> E[Degraded reference clips]
    C --> F[dataset.jsonl]
    E --> F
    F --> G[ltx-trainer IC-LoRA]
```

Each clip gets **one** set of degradation parameters for all of its frames, so the damage is consistent over time
like real footage, instead of flickering from frame to frame. Only sensor noise is redrawn per frame.

## Installation

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/JonathanColetti/ltx-face-restore.git
cd ltx-face-restore
uv sync
```

## Quickstart

**1. Check the degradation on one clip.** This writes a side-by-side video, clean on the left and degraded on the
right:

```bash
uv run ltx-face-restore preview path/to/clip.mp4 preview.mp4 --seed 3
```

**2. Build the training pairs.** The input folder holds clean face clips, either video files or folders of frames
(the layout of the VFHQ zips):

```bash
uv run ltx-face-restore make-pairs data/clean data/pairs --copies 2 --seed 0
```

```text
data/pairs/
├── clean/<clip>_w<i>.mp4            512x512, 49-frame target clips
├── reference/<clip>_w<i>_d<k>.mp4   degraded copies of each target
├── dataset.jsonl                    {"video", "reference_video", "caption"} per pair
└── degradations.jsonl               parameters used for each reference clip
```

Options: `--size` (divisible by 32), `--num-frames` (8k + 1), `--fps` for folders of frames, `--caption`, and
`--captions captions.json` to give clips their own captions.

**3. Make validation clips.** Run `make-pairs` on held-out clips (such as VFHQ-Test) into `data/val`, then copy
two of its reference clips to `data/val/reference/val_0.mp4` and `val_1.mp4`, the paths the config expects.

**4. Train.** Set the model paths in [`configs/face_restore_ic_lora.yaml`](configs/face_restore_ic_lora.yaml),
then run Lightricks' trainer from a checkout of `Lightricks/LTX-2/packages/ltx-trainer`:

```bash
uv run python scripts/preprocess.py /path/to/ltx-face-restore/configs/face_restore_ic_lora.yaml
uv run python scripts/train.py /path/to/ltx-face-restore/configs/face_restore_ic_lora.yaml
```

The trainer recommends an **80 GB GPU** (H100 or A100), or about 32 GB with `quantization: "int8-quanto"`.

### Python API

```python
from pathlib import Path

import numpy as np

from ltx_face_restore import DegradationRanges, PairsConfig, degrade_frame, make_pairs, sample_params

rng = np.random.default_rng(0)
params = sample_params(rng, DegradationRanges(downscale=(2.0, 8.0)))
degraded = degrade_frame(frame, params, rng)  # frame: uint8 HxWx3 BGR

make_pairs(Path("data/clean"), Path("data/pairs"), PairsConfig(copies=2, seed=0))
```

## Data

The model is trained on [VFHQ](https://liangbinxie.github.io/projects/vfhq/) (about 15,000 high quality face clips
from YouTube interviews).

| Download | Size | Clips | Use |
| --- | --- | --- | --- |
| VFHQ-Test | 2.37 GB | 100 | validation and evaluation |
| VFHQ-512 | 1.2 TB | 15,381 | training, already 512x512 |
| VFHQ_zips | 2.8 TB | 15,204 | training, original resolution |

The official files are on Baidu Netdisk (metadata also on OneDrive). A first run does not need the full set: a
few hundred clips is a reasonable start.

> [!IMPORTANT]
> VFHQ is for **non-commercial research only** and may not be redistributed. Its data never goes in this repo
> (`data/` is git-ignored), and weights trained on it will be released for non-commercial research use only.
> The code in this repo is MIT licensed.

## Roadmap

- [x] Temporally consistent degradation pipeline
- [x] Pair builder for videos and frame folders, with LTX shape checks
- [x] LTX-2.5 IC-LoRA training config
- [ ] Face detection and cropping for raw footage
- [ ] First training run and validation videos
- [ ] Evaluation against the Detailer IC-LoRA, DicFace and PGTFormer: PSNR, SSIM, LPIPS, ArcFace identity
      similarity and temporal consistency
- [ ] Weights on Hugging Face and a ComfyUI workflow

## Development

```bash
uv sync
uv run pre-commit install
uv run pytest
```

Ruff (with the rule set of [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2)), strict mypy and the tests run
on every pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Responsible use

This model restores the face that is already in a video. It is not trained to change who someone is. Do not use
it to make footage of real people look more authentic than it is, for example to pass off generated or
manipulated video as genuine.

## Acknowledgements

Built on [LTX-2](https://github.com/Lightricks/LTX-2) and its `ltx-trainer` by Lightricks, and trained on
[VFHQ](https://liangbinxie.github.io/projects/vfhq/) (Xie et al., CVPR Workshops 2022).

## Citation

If this is useful in your work, use the **Cite this repository** button on GitHub, which reads
[CITATION.cff](CITATION.cff).
