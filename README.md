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
    S[CC BY and consented<br/>source videos] --> A[curate: license check,<br/>scene cuts, face crop,<br/>sharpness filter]
    A --> B[Clean 512x512,<br/>49-frame clips]
    B --> D[make-pairs: degrade once per clip:<br/>blur, resize, noise, JPEG, H.264]
    B --> F[dataset.jsonl]
    D --> F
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

**1. Download source videos.** Any list of YouTube URLs or IDs works, for example the TalkingHead-1KH video list
or CC BY entries from PleIAs/YouTube-Commons. yt-dlp saves an `.info.json` next to each video, which `curate` reads
for the license and credits, and the filter skips anything that is not CC BY:

```bash
uvx yt-dlp -a video_ids.txt \
  -f "bv*[height>=1080][vcodec^=avc1]/bv*[height>=1080]" \
  --match-filters "license~='Creative Commons Attribution'" \
  --write-info-json --download-archive data/sources/archive.txt \
  -o "data/sources/%(id)s.%(ext)s"
```

**2. Curate clean face clips.** This keeps only CC BY videos, splits them at scene cuts, finds one dominant face
with [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT, downloaded on first
use), and keeps steady, sharp windows whose crop is at least 512 px, so targets are never upscaled:

```bash
uv run ltx-face-restore curate data/sources data/curated
```

```text
data/curated/
├── clips/<source>_f<start>.mp4   clean 512x512, 49-frame clips
├── manifest.jsonl                source, license, crop box and scores per clip
└── CREDITS.md                    attribution for every source video
```

The sharpness score is the Laplacian variance of the face at 256 px. Calibrate it on your footage: run once with
`--min-sharpness 0`, look at the clips at the low end of `manifest.jsonl`, and rerun with a threshold above them.
For your own recordings, which have no `.info.json`, pass the license for the whole folder:
`--license "own recording, signed release"`.

**3. Check the degradation on one clip.** This writes a side-by-side video, clean on the left and degraded on the
right:

```bash
uv run ltx-face-restore preview data/curated/clips/<clip>.mp4 preview.mp4 --seed 3
```

**4. Build the training pairs:**

```bash
uv run ltx-face-restore make-pairs data/curated/clips data/pairs --copies 2 --seed 0
```

```text
data/pairs/
├── clean/<clip>_w<i>.mp4            512x512, 49-frame target clips
├── reference/<clip>_w<i>_d<k>.mp4   degraded copies of each target
├── dataset.jsonl                    {"video", "reference_video", "caption"} per pair
└── degradations.jsonl               parameters used for each reference clip
```

`make-pairs` also accepts folders of frames, and options for `--size` (divisible by 32), `--num-frames` (8k + 1),
`--caption`, and `--captions captions.json` for per-clip captions.

**5. Make validation clips.** Hold out a few source videos, run `curate` and `make-pairs` on them into `data/val`,
and copy two reference clips to `data/val/reference/val_0.mp4` and `val_1.mp4`, the paths the config expects.

**6. Train.** Set the model paths in [`configs/face_restore_ic_lora.yaml`](configs/face_restore_ic_lora.yaml),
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

Every training clip comes from a source whose license allows the trained weights to be released publicly under
the LTX-2.x Community License, which permits commercial use. Non-commercial datasets such as VFHQ and CelebV-HQ
are not used, even for experiments.

| Source | License | Role |
| --- | --- | --- |
| [TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH) video list | Videos CC BY 3.0, list MIT | Large pool of talking heads, filtered hard |
| CC BY YouTube videos, e.g. from [PleIAs/YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) | CC BY | Recent 1080p and 4K footage, more identities |
| Self-recorded 4K clips | Owned, with a signed [release](docs/release-form.md) | The sharpest targets |
| [Microsoft VCD2](https://github.com/microsoft/VCD) | CDLA-Permissive-2.0, consented participants | Extra consented identities and evaluation |

The target is 2,000 to 3,000 clean clips from several hundred people. Expect `curate` to keep a small fraction of
what you download: VFHQ kept 7.55% of its source videos with similar filters.

Downloading from YouTube is against YouTube's terms of service, even for CC BY videos. Licenses on YouTube are set
by uploaders. Keep each `.info.json`, which records the license at download time.

### Releasing the dataset

The plan is to publish `manifest.jsonl` (source video IDs, frame ranges and crop boxes), `CREDITS.md` and the
scripts, so anyone can rebuild the clips, as TalkingHead-1KH and VFHQ do. CC BY also allows sharing the processed
clips with credit, so they may go on Hugging Face with a takedown contact. Self-recorded clips are shared only
when the person ticked the dataset box on their release form.

## Roadmap

- [x] Temporally consistent degradation pipeline
- [x] Pair builder for videos and frame folders, with LTX shape checks
- [x] LTX-2.5 IC-LoRA training config
- [x] License-checked face curation for raw footage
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

Built on [LTX-2](https://github.com/Lightricks/LTX-2) and its `ltx-trainer` by Lightricks. Face detection uses
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). The curation filters follow
VFHQ (Xie et al., CVPR Workshops 2022) and source lists come from TalkingHead-1KH (Wang et al., CVPR 2021) and
YouTube-Commons. Every source video is credited in the dataset's `CREDITS.md`.

## Citation

If this is useful in your work, use the **Cite this repository** button on GitHub, which reads
[CITATION.cff](CITATION.cff).
