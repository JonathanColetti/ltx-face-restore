<h1 align="center">LTX Face Restore</h1>

<p align="center">
  An IC-LoRA for <a href="https://github.com/Lightricks/LTX-2">LTX-2.5</a> that restores blurry, compressed or noisy
  face video, keeping the same identity, expression and motion. Trained only on CC BY footage.
</p>

<p align="center">
  <a href="https://github.com/JonathanColetti/ltx-face-restore/actions/workflows/ci.yml"><img src="https://github.com/JonathanColetti/ltx-face-restore/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-LoRA-yellow" alt="Model on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-1,923%20clips-yellow" alt="Dataset on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/LTX--2.5-IC--LoRA-purple.svg" alt="LTX-2.5 IC-LoRA">
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Before and after: degraded face video on the left of each pair, restored on the right" width="100%">
  <br>
  <sub>Held-out test clips that were never seen in training. Left of each pair: the degraded input. Right: this LoRA.
  Credits are under <a href="#results">Results</a>.</sub>
</p>

## News

- **2026-12-23** Ready-made ComfyUI workflow: [`comfyui/ltx-2.5-face-restore.json`](comfyui/ltx-2.5-face-restore.json).
- **2026-12-23** ComfyUI tested: Lightricks' LTX-2.5 V2V IC-LoRA workflow runs the LoRA on an A100 and on a 24 GB
  RTX 4090, with the same scores as the Python route. See [ComfyUI](#comfyui).
- **2026-12-22** First release, v0.1: dataset, LoRA weights, evaluation against Lightricks Restore and a
  VFHQ-trained model, and every log and seed needed to repeat it.

## Contents

- [Highlights](#highlights)
- [Quick start: restore a video](#quick-start-restore-a-video)
  - [Which file do I download?](#which-file-do-i-download)
  - [ComfyUI](#comfyui)
  - [Python](#python)
  - [Recommended settings and hardware](#recommended-settings-and-hardware)
- [Results](#results)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Dataset](#dataset)
- [Train your own](#train-your-own)
- [Reproduce this release](#reproduce-this-release)
- [Roadmap](#roadmap)
- [Responsible use](#responsible-use) · [License](#license) · [Acknowledgements](#acknowledgements) · [Citation](#citation)

## Highlights

- **Made for faces.** Lightricks' IC-LoRAs for LTX-2.5 are general-purpose; the closest, Restore, targets black and
  white archive film. This one is trained only on face close-ups with modern damage: H.264 and JPEG compression,
  downscaling, blur and sensor noise.
- **Better than the official Restore LoRA and a VFHQ-trained model on faces.** On 40 held-out clips it cuts
  perceptual error (LPIPS) by 59% from the input, 21% against Lightricks Restore and 27% against KEEP (trained on
  VFHQ), keeps identity, and flickers less. See [Results](#results).
- **Clean data.** 1,923 clips from 341 YouTube channels, CC BY only. No VFHQ, CelebV-HQ or other non-commercial
  data, so the weights can be released under the LTX-2.x Community License.
- **Reproducible.** Data build, filters, training and evaluation are scripted, with seeds, pinned commits and logs
  for every step.

## Quick start: restore a video

### Which file do I download?

From the [model repo](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora) you need **one file**:

| File | Use it? |
| --- | --- |
| `ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors` | **Yes.** The LoRA (step 3000, 1.3 GB, ComfyUI format) |
| `comfyui/ltx-2.5-face-restore.json` | For ComfyUI: the ready-made workflow (also in this GitHub repo) |
| `face_restore_ic_lora/checkpoints/step_*/weights.safetensors` | Only to compare training steps; `step_03000` is the same file as above |
| `face_restore_ic_lora/eval/`, `samples/`, `logs/`, `wandb/` | No. Evaluation, validation videos and training logs |

It is **not a standalone model**. It runs on top of the LTX-2.5 **distilled** model from
[Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (accept its terms first), and it needs the degraded
video as the IC-LoRA reference: it restores the clip you give it, it does not generate from text alone.

Downloads are gated with instant approval: log in to Hugging Face, tick the two license boxes on the
[model page](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora) and the files unlock straight away.
Command-line downloads need `hf auth login` first. See [License](#license) for why.

### ComfyUI

Use the ready-made workflow, [`comfyui/ltx-2.5-face-restore.json`](comfyui/ltx-2.5-face-restore.json): Lightricks'
LTX-2.5 V2V IC-LoRA workflow with this LoRA and its settings already applied. Tested on an RTX 4090 24 GB and an
A100 80 GB ([results](results/comfyui-check)).

1. Install [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and
   [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo).
2. Drag `ltx-2.5-face-restore.json` into ComfyUI.
3. Download every model in its **Model Links** note into the folders it shows (accept the LTX-2.5 terms and this
   LoRA's terms on Hugging Face first), including `ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors` into `ComfyUI/models/loras/`.
4. Load your 512x512 face clip in **Load Video** and run. The result appears in **Save Video**.

<details>
<summary>Or set up Lightricks' original workflow yourself</summary>

Open [`LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/master/example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json)
from ComfyUI-LTXVideo and change these settings (the ready-made file is exactly this):

| Where | Setting | Change |
| --- | --- | --- |
| **Load Models** | IC-LoRA (Deblur by default) | this LoRA, strength 1.0 |
| **Input Parameters** | use image input | **off** (it is on by default and feeds the Load Image still into the video) |
| **Input Parameters** | enhance positive prompt | leave off |
| **Source Video** (open the subgraph) | Resize Image/Mask, shorter side | **512** instead of 544, the training size |
| **Prompt (positive)** | text | the training caption, under [Python](#python) |
| **Sampler** | noise seed | 0, the evaluation seed (optional) |
| **Load Image** | image | any image file (it is not used), or replace the node with **Empty Image**: it runs even with use image input off, and fails if its file is missing |

</details>

[`scripts/run_comfyui_check.sh`](scripts/run_comfyui_check.sh) tests either route on a fresh GPU machine: it loads
the workflow in the ComfyUI frontend, runs test clips and scores them. The ready-made file is built from
Lightricks' by [`scripts/make_comfyui_workflow.py`](scripts/make_comfyui_workflow.py) and is under the LTX-2
Community License; see [`comfyui/`](comfyui).

### Python

This is the code path [`scripts/evaluate.py`](scripts/evaluate.py) runs. Install the pipelines from
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2), download the LTX-2.5 split files, then:

```python
import torch
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import OffloadMode

m = "models"  # the LTX-2.5 split files, laid out as in the Lightricks/LTX-2.5 repo
pipeline = ICLoraPipeline(
    model_paths=ModelPaths.from_split(
        transformer_path=f"{m}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        text_encoder_path=f"{m}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        video_vae_path=f"{m}/vae/ltx-2.5-video-vae-bf16.safetensors",
        audio_vae_path=f"{m}/vae/ltx-2.5-audio-vae-bf16.safetensors",
    ),
    spatial_upsampler_path=f"{m}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    loras=[
        LoraPathStrengthAndSDOps("ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors", 1.0, LTXV_LORA_COMFY_RENAMING_MAP)
    ],
    stages=[ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES))],
    offload_mode=OffloadMode.CPU,
)
with torch.inference_mode():
    result = pipeline(
        prompt=CAPTION,
        seed=0,
        height=512,
        width=512,
        num_frames=49,
        frame_rate=25.0,
        images=[],
        video_conditioning=[("face_512.mp4", 1.0)],
    )
# result.video: float RGB frames in [0, 1]
```

`CAPTION` is the prompt every training pair used:

```text
A close-up video of a person's face, restored to sharp, natural, high quality detail with clean skin texture, clear eyes and teeth, keeping the same identity, expression and motion.
```

The input should look like the training clips: a square crop around one face, resized to 512x512, 49 frames.
`ltx-face-restore curate` (see [Train your own](#train-your-own)) makes exactly those crops from any video.

### Recommended settings and hardware

| Setting | Value | Why |
| --- | --- | --- |
| Base model | LTX-2.5 22B **distilled**, bf16 | What the evaluation used; IC-LoRA pipelines are distilled-only |
| Resolution | 512x512 face crop | The training resolution |
| Frames | 49 (any 8k + 1 works) | The training length |
| Steps | 8 (`DISTILLED_SIGMA_VALUES`), one stage | Distilled schedule |
| LoRA strength | 1.0 | Evaluated value |
| Reference strength | 1.0 | Evaluated value |
| Seed | 0 | Evaluation seed |

| Hardware | Status |
| --- | --- |
| RTX 4090 24 GB, ComfyUI | **Tested.** About 15 s per 49-frame clip after a first run of about 85 s that loads the models. ComfyUI streams the weights from system RAM: the process peaked at 71 GB of RAM on a 108 GB machine |
| A100 80 GB, ComfyUI | **Tested.** About 18 s per clip after a first run of about 60 s |
| A100 80 GB, Python, CPU offload | **Tested.** About 95 s per clip. Without offload, bf16 22B plus the fused rank-128 LoRA runs out of memory |
| H100 80 GB | Expected to work, faster; not tested |
| Under 24 GB VRAM, or less system RAM | Not tested; ComfyUI may still run it, more slowly. Reports welcome |

Linux, Windows and macOS make no difference to the weights: anything that runs LTX-2.5 can load them.

## Results

Evaluated on 40 clips from the held-out test split (12 YouTube channels that never appear in training), each
degraded once with seed 0. 512x512, 49 frames, distilled LTX-2.5, 8 steps, one A100 80 GB.

| Method | Trained on | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Degraded input | | 29.28 | 0.836 | 0.275 | 0.924 | 3.57 |
| [KEEP](https://github.com/jnjaby/KEEP) (ECCV 2024) | VFHQ | 28.60 | 0.852 | 0.156 | 0.838 | 3.70 |
| [Lightricks Restore IC-LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Restore) | 151 archive film pairs | 26.67 | 0.846 | 0.144 | 0.902 | 3.09 |
| **Ours, step 1500** | CC BY clips (this repo) | 29.50 | **0.878** | 0.129 | **0.930** | **2.76** |
| **Ours, step 3000** | CC BY clips (this repo) | **29.57** | **0.878** | **0.113** | 0.929 | 2.78 |

- **LPIPS** (perceptual distance to the clean clip) drops by 59% from the input, and is 21% lower than Restore.
- **Identity** is SFace cosine similarity to the clean face. Ours keeps it at or slightly above the input, while
  Restore lowers it, as its model card warns ("faces can read slightly beautified").
- **PSNR** barely moves: a generative model invents plausible detail rather than the exact pixels, and PSNR
  penalises that. Restore's drop comes mostly from shifting colour and contrast; it was trained to colourise
  black and white archive film.
- **Flicker** is the mean difference between frame-to-frame changes in the output and in the clean clip.

The test damage is synthetic and drawn from the same ranges as training, which favours this LoRA; Restore was built
for a different job. Per-clip scores, the resolved config and the environment are in
[results/first-run](results/first-run).

### ComfyUI gives the same results

The first 10 test clips were restored again through Lightricks' ComfyUI workflow
([`scripts/run_comfyui_check.sh`](scripts/run_comfyui_check.sh), settings as in [ComfyUI](#comfyui)) and scored
with the same code:

| Same 10 clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.10 | 0.847 | 0.228 | 0.920 | 3.41 |
| Ours, step 3000, Python route | 30.16 | 0.891 | 0.080 | 0.929 | 2.42 |
| Ours, step 3000, ComfyUI | 30.17 | 0.902 | 0.068 | 0.930 | 2.43 |

ComfyUI scored slightly better on LPIPS for all 10 clips. The cause is not isolated: the two routes are separate
implementations with different noise, and ComfyUI used the clip's own frame rate (30 fps) where the Python
evaluation passed 25. These 10 clips come from 2 of the 12 test channels.
Details, timings and memory: [results/comfyui-check](results/comfyui-check).

### Compared with a model trained on VFHQ

VFHQ is non-commercial, so it was not used for training here. To compare against VFHQ-level results anyway,
[KEEP](https://github.com/jnjaby/KEEP), a video face restoration model trained on VFHQ, was run on the same 40 test
clips with [`scripts/run_keep_baseline.sh`](scripts/run_keep_baseline.sh) (evaluation only; its weights and outputs
are not redistributed, only the scores). It was given each degraded clip as in-the-wild video, the mode its README
recommends for real footage: it detects and aligns the face, restores it, pastes it back, and upsamples the
background with Real-ESRGAN.

This LoRA beats it on every metric. KEEP sharpens strongly (LPIPS 0.156, well below the input's 0.275) but changes
faces: identity falls to 0.838, below the degraded input, and it sometimes removes thin details such as rimless
glasses. Two caveats: KEEP is a 4x super-resolution model and these inputs are 512 px clips degraded with this
repo's recipe, not VFHQ's; and KEEP is a far smaller model that needs much less memory (its 45 s per clip on an
RTX 4090 includes loading its models for every clip). Scores and environment: [results/keep-vfhq](results/keep-vfhq).

The data itself compares as follows: the same kind of filters (scene cuts, face size, sharpness, one dominant face),
the same crop resolution (median 994 px against VFHQ's 700 to 1000 px), about a ninth of the clips (1,923 against
16,827), and a licence that allows the weights to be released.

![Test clips: degraded input, Lightricks Restore, ours (step 3000), original](docs/images/test-comparison.jpg)

*Held-out test clips, middle frame. Columns: degraded input, Lightricks Restore, ours at step 3000, original.
Ours keeps the original colour and recovers glasses, beard and eyes; under the heaviest damage (top row) it can get
fine expression details such as the mouth shape wrong.*

![Validation clip at step 0 and step 2000](docs/images/validation-progress.jpg)

*Validation clip during training. Columns: degraded input, step 0, step 2000, original.*

**Credits (CC BY)** for the clips on this page: "FRENCH MUSLIM FOOTBALLER REFUSES TO HOLD ALCOHOL" by Smile 2 Jannah
(youtube.com/watch?v=3nJexBvb5UY); "Tamil speaking countries in world! | ThamizhQ" by WHY
(youtube.com/watch?v=7UQMqOkGD8M); "Why Is Pyrocynical Wearing Makeup?" by Cold Ones Clips
(youtube.com/watch?v=1rxyrZUtm_g).

<details>
<summary><b>Training run details</b></summary>

| | |
| --- | --- |
| Data | 1,800 train clips x 2 degraded copies, 62 val, 61 test, split by channel |
| Recipe | LoRA rank 128, alpha 128, AdamW lr 1e-4 cosine, batch 1, 3,000 steps, seed 42, 512x512x49 |
| Hardware | 1x A100 SXM4 80 GB on vast.ai, about 3 s per step; 3.8 h for preprocessing, training and validation, 2.8 h evaluation |
| Cost | about $6 for the GPU run, about $23 on vast.ai for the whole project including data building and smoke tests |

</details>

## FAQ and troubleshooting

<details>
<summary><b>It loads but nothing happens / the output ignores my video</b></summary>

This is an IC-LoRA: the degraded video must be passed as the **reference** (`video_conditioning` in Python, the
IC-LoRA guide node in ComfyUI). Loading it like an ordinary LoRA in a text-to-video graph does nothing useful.
</details>

<details>
<summary><b>ComfyUI: the output drifts toward a still image, or Load Image fails</b></summary>

Use the [ready-made workflow](comfyui/ltx-2.5-face-restore.json), which avoids both. In Lightricks' original,
**use image input** (on the **Input Parameters** node) ships turned on, so the still in **Load Image** becomes the
opening frame: turn it off. Load Image still runs with it off and fails if its file (`example.png` by default) is
missing, so give it any image or replace it with an **Empty Image** node.
</details>

<details>
<summary><b>Can I load it without LTX-2.5?</b></summary>

No. It is an adapter for the LTX-2.5 22B distilled transformer. It will not work on LTX-2.3, LTX-2 or other video
models.
</details>

<details>
<summary><b>Out of memory</b></summary>

In ComfyUI, a 24 GB card works (tested on an RTX 4090), but it needs a lot of system RAM: the ComfyUI process
peaked at 71 GB. In Python, use CPU offload (`OffloadMode.CPU`), which the tested setup needs even on 80 GB. Either
way, keep the clip at 512x512 and 49 frames.
</details>

<details>
<summary><b>My whole video is 1080p, not a face crop</b></summary>

The LoRA was trained on 512x512 crops around one face. Crop the face first (`ltx-face-restore curate` does this),
restore it, and paste it back. Running it on a full frame is untested.
</details>

<details>
<summary><b>Will there be other versions (fp8, GGUF, LTX-2.3)?</b></summary>

Not yet. Only the bf16 LoRA trained on LTX-2.5 is released. Open an issue if you need another format; with the
[reproduce](docs/reproduce.md) scripts anyone can retrain on another base.
</details>

<details>
<summary><b>Does it work on black and white footage or children?</b></summary>

Neither was in training: black and white clips and apparent children were filtered out. Results on them are
unknown. For archive film, Lightricks' Restore LoRA is the better fit.
</details>

<details>
<summary><b>I am in the dataset and want to be removed</b></summary>

Open an issue on this repo or a discussion on the dataset page with the video ID. The clip will be removed from the
next version.
</details>

## Dataset

[`JonathanColetti/ltx-face-restore-pairs`](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs)
holds the clean clips, the degraded/clean training pairs, `CREDITS.md` for every source channel, and the build logs.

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

## Train your own

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/JonathanColetti/ltx-face-restore.git
cd ltx-face-restore
uv sync
```

IC-LoRA (in-context LoRA) learns a video-to-video mapping from pairs: a **reference** clip the model conditions on,
and the **target** clip it should produce. Here the reference is a degraded face clip and the target is the clean
original.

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

<details>
<summary><b>Python API for the degradation and pair builder</b></summary>

```python
from pathlib import Path

import numpy as np

from ltx_face_restore import DegradationRanges, PairsConfig, degrade_frame, make_pairs, sample_params

rng = np.random.default_rng(0)
params = sample_params(rng, DegradationRanges(downscale=(2.0, 8.0)))
degraded = degrade_frame(frame, params, rng)  # frame: uint8 HxWx3 BGR

make_pairs(Path("data/clean"), Path("data/pairs"), PairsConfig(copies=2, seed=0))
```

</details>

## Reproduce this release

[docs/reproduce.md](docs/reproduce.md) has every command, from the video ID list to the evaluation table. The
dataset build, training and evaluation each write their commits, package versions, seeds and stdout next to their
outputs, and those logs are uploaded with the dataset and the model.

### Releasing the dataset

The plan is to publish `manifest.jsonl` (source video IDs, frame ranges and crop boxes), `CREDITS.md` and the
scripts, so anyone can rebuild the clips, as TalkingHead-1KH and VFHQ do. CC BY also allows sharing the processed
clips with credit, so they may go on Hugging Face with a takedown contact. Self-recorded clips are shared only
when the person ticked the dataset box on their release form.

## Roadmap

- [x] Temporally consistent degradation pipeline and pair builder
- [x] License-checked face curation, dataset build, quality filters and channel-level splits
- [x] First training run, evaluation against Lightricks Restore and a VFHQ-trained model
- [x] Weights, logs and dataset on Hugging Face (private repos for now)
- [x] Test the LoRA in Lightricks' ComfyUI workflow (A100 and RTX 4090)
- [x] Ready-made ComfyUI workflow with these settings applied
- [ ] Evaluation on real (not synthetic) low-quality footage, and on more test channels
- [ ] Public release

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
manipulated video as genuine, or to identify people. The LTX-2.x Community License's use restrictions apply.

## License

- Code: [MIT](LICENSE).
- LoRA weights: a derivative of LTX-2.5, distributed under the
  [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), a copy of which ships with
  the weights. Its use restrictions (Section 4 and Attachment A) apply in full, and entities with annual revenue of
  $10M or more need a paid license from Lightricks for any use other than a Non-Commercial Purpose.
  Section 3.5 forbids passing a derivative to such an entity without that license, so the Hugging Face download
  asks you to confirm this first (instant, automatic approval, like Lightricks' own repos).
- ComfyUI workflow: a modified copy of Lightricks' workflow, under the LTX-2 Community License
  ([`comfyui/LICENSE-LTX-2`](comfyui/LICENSE-LTX-2)).
- Dataset: clips from CC BY videos, credited in `CREDITS.md`; the processed clips are shared under CC BY with the
  same credits.

## Acknowledgements

Built on [LTX-2](https://github.com/Lightricks/LTX-2) and its `ltx-trainer` by Lightricks. Face detection uses
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). The curation filters follow
VFHQ (Xie et al., CVPR Workshops 2022) and source lists come from TalkingHead-1KH (Wang et al., CVPR 2021) and
YouTube-Commons. Every source video is credited in the dataset's `CREDITS.md`. The VFHQ comparison runs
[KEEP](https://github.com/jnjaby/KEEP) (Feng et al., ECCV 2024) for evaluation only, under its S-Lab License; its
weights and outputs are not redistributed. The README layout follows KEEP's.

## Citation

If this is useful in your work, use the **Cite this repository** button on GitHub, which reads
[CITATION.cff](CITATION.cff).
