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
> **First run done.** The dataset (1,923 CC BY clips) and the LoRA are trained, evaluated and stored in private
> Hugging Face repos. A ComfyUI workflow and a public release are next. Every command, seed and log needed to
> rebuild them is in [docs/reproduce.md](docs/reproduce.md).

## Results

Evaluated on 40 clips from the held-out test split (12 YouTube channels that never appear in training), each
degraded once with seed 0. 512x512, 49 frames, distilled LTX-2.5, 8 denoising steps, one A100 80 GB.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.28 | 0.836 | 0.275 | 0.924 | 3.57 |
| [Lightricks Restore IC-LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Restore) | 26.67 | 0.846 | 0.144 | 0.902 | 3.09 |
| **Ours, step 1500** | 29.50 | **0.878** | 0.129 | **0.930** | **2.76** |
| **Ours, step 3000** | **29.57** | **0.878** | **0.113** | 0.929 | 2.78 |

- **LPIPS** (perceptual distance to the clean clip) drops by 59% from the input, and is 21% lower than Restore.
- **Identity** is SFace cosine similarity to the clean face. Ours keeps it at or slightly above the input, while
  Restore lowers it, as its model card warns ("faces can read slightly beautified").
- **PSNR** barely moves: a generative model invents plausible detail rather than the exact pixels, and PSNR
  penalises that. Restore's drop in PSNR comes mostly from shifting colour and contrast, since it was trained to
  colourise black and white archive film.
- **Flicker** is the mean difference between frame-to-frame changes in the output and in the clean clip.

Restore was built for a different job (archive film), so this shows ours is better at modern compressed face
video, not better in general. Per-clip scores, the resolved config and the environment are in
[results/first-run](results/first-run).

![Test clips: degraded input, Lightricks Restore, ours (step 3000), original](docs/images/test-comparison.jpg)

*Held-out test clips, middle frame. Columns: degraded input, Lightricks Restore, ours at step 3000, original.
Ours keeps the original colour and recovers glasses, beard and eyes; under the heaviest damage (top row) it can get
fine expression details such as the mouth shape wrong. Sources, CC BY: "FRENCH MUSLIM FOOTBALLER REFUSES TO HOLD
ALCOHOL" by Smile 2 Jannah (youtube.com/watch?v=3nJexBvb5UY) and "Tamil speaking countries in world! | ThamizhQ"
by WHY (youtube.com/watch?v=7UQMqOkGD8M).*

![Validation clip at step 0 and step 2000](docs/images/validation-progress.jpg)

*Validation clip during training. Columns: degraded input, step 0, step 2000, original. Source, CC BY: "Why Is
Pyrocynical Wearing Makeup?" by Cold Ones Clips (youtube.com/watch?v=1rxyrZUtm_g).*

### Compared with VFHQ

VFHQ is non-commercial, so no model was trained on it here and there is no head-to-head number. What can be
compared is the data: this dataset uses the same kind of filters (scene cuts, face size, sharpness, one dominant
face) and has the same crop resolution (median 994 px against VFHQ's 700 to 1000 px), with about a ninth of the
clips (1,923 against 16,827) and a licence that allows the weights to be released. That was enough to beat the
official general-purpose Restore LoRA on faces after 3,000 steps.

### Training run

| | |
| --- | --- |
| Data | 1,800 train clips x 2 degraded copies, 62 val, 61 test, split by channel |
| Recipe | LoRA rank 128, alpha 128, AdamW lr 1e-4 cosine, batch 1, 3,000 steps, seed 42, 512x512x49 |
| Hardware | 1x A100 SXM4 80 GB on vast.ai, about 3 s per step; 3.8 h for preprocessing, training and validation, 2.8 h evaluation |
| Cost | about $6 for the GPU run, about $23 on vast.ai for the whole project including data building and smoke tests |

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

| Source | License | Status |
| --- | --- | --- |
| [TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH) video list | Videos CC BY 3.0, list MIT | Used in the first run: 2,899 video IDs, about half still online at 1080p and CC BY |
| CC BY YouTube videos from [PleIAs/YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) | CC BY | Script ready, 14k candidate IDs; paused to stay under YouTube's rate limits |
| Self-recorded 4K clips | Owned, with a signed [release](docs/release-form.md) | Optional, for later versions |
| [Microsoft VCD2](https://github.com/microsoft/VCD) | CDLA-Permissive-2.0, consented participants | Optional, for later versions |

Hosted datasets that were checked and not used: [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo)
is CC BY but every sampled video is 360p, too small for 512 px face targets; THVD hosts only a CSV and sells the
videos; TalkingCelebs, CelebV-HQ and VFHQ are non-commercial.

`scripts/build_dataset.py` downloads a 3-minute section of each video and curates it in parallel, backing off when
YouTube asks for a bot check. `scripts/finalize_dataset.py` then keeps a clip only if it passes every filter below,
each checked by eye on contact sheets of the pilot data:

| Filter | Threshold | Drops |
| --- | --- | --- |
| License (yt-dlp metadata) | CC BY only | NonCommercial, ShareAlike, NoDerivs, standard YouTube license |
| Face crop | at least 512 px | Anything that would need upscaling |
| Face sharpness (Laplacian variance at 256 px) | at least 60 | Soft, out of focus or heavily compressed faces |
| Non-rigid motion (residual after a similarity warp) | at least 5 | Slideshows and pans over still photos |
| Zero-shot CLIP "a photo of a real person" | at least 0.5 | Cartoons, anime, game footage, posters, apparent young children |
| Colourfulness (Hasler and Suesstrunk) | at least 5 | Black and white footage |
| Clips per channel | at most 15 | One channel dominating the data |

Test and validation splits are chosen by channel, so no person in them appears in training. VFHQ has 16,827 clips
from about 7,000 videos; this first run is projected at about 2,000 clips. IC-LoRAs need far less data
than training from scratch: Lightricks' Restore IC-LoRA was trained on 151 pairs.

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
- [x] Dataset build, quality filters and channel-level splits (`scripts/`)
- [x] First training run and validation videos
- [x] Evaluation against Lightricks' Restore IC-LoRA and the degraded input: PSNR, SSIM, LPIPS, SFace identity
      similarity and temporal flicker (`scripts/evaluate.py`)
- [ ] Evaluation on real (not synthetic) low-quality footage, and on more test channels
- [x] Weights, logs and dataset on Hugging Face (private repos for now)
- [ ] Public release and a ComfyUI workflow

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
