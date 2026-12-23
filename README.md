<h1 align="center">LTX Face Restore</h1>

<p align="center">
  An IC-LoRA for <a href="https://github.com/Lightricks/LTX-2">LTX-2.5</a> that restores blurry, compressed or noisy
  face video, keeping the same identity, expression and motion. Trained only on CC BY footage.
</p>

<p align="center">
  <a href="https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora"><img src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Model on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs"><img src="https://img.shields.io/badge/Dataset-1%2C845%20CC%20BY%20clips-FFD21E?logo=huggingface&logoColor=black" alt="Dataset on Hugging Face"></a>
  <a href="comfyui/ltx-2.5-face-restore.json"><img src="https://img.shields.io/badge/ComfyUI-workflow-2E6BE6" alt="ComfyUI workflow"></a>
  <a href="https://github.com/Lightricks/LTX-2"><img src="https://img.shields.io/badge/LTX--2.5-IC--LoRA-7B3FE4" alt="LTX-2.5 IC-LoRA"></a>
  <a href="https://github.com/JonathanColetti/ltx-face-restore/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/JonathanColetti/ltx-face-restore/ci.yml?branch=main&label=tests&logo=github" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-3DA639" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Before and after: degraded face video on the left of each pair, restored on the right" width="100%">
  <br>
  <sub>Test clips the model never saw in training. Left of each pair: the degraded input. Right: this LoRA.
  Credits are under <a href="#results">Results</a>.</sub>
</p>

## News

- **23 Dec 2026** Runs at home: smaller versions of LTX-2.5 run on a 16 GB card with 25 to 42 GB of RAM, at the same
  quality. Ready-made [int8](comfyui/ltx-2.5-face-restore-int8.json) and [GGUF](comfyui/ltx-2.5-face-restore-gguf.json)
  workflows. See [What hardware do I need?](#what-hardware-do-i-need)
- **23 Dec 2026** The `restore` command now restores every face in a shot, up to 4 by default. See
  [results/multi-face-check](results/multi-face-check).
- **23 Dec 2026** Public release: the code, the [LoRA](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora)
  and the [dataset](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs) are now open to everyone.
- **23 Dec 2026** v0.2: retrained after an [audit of the dataset](results/dataset-audit) found 78 clips that showed
  footage the uploader did not film. Those clips are gone from the dataset and from training. Scores are about the
  same as v0.1. See [results/v0.2](results/v0.2).
- **23 Dec 2026** New `restore` command: give it a whole video and it finds the face, restores it in 2 second pieces
  and pastes it back, keeping the audio. Tested on an A100. See [Restore a whole video](#restore-a-whole-video).
- **23 Dec 2026** A ComfyUI workflow, ready to use: [`comfyui/ltx-2.5-face-restore.json`](comfyui/ltx-2.5-face-restore.json).
- **23 Dec 2026** Tested in ComfyUI. The LTX-2.5 V2V IC-LoRA workflow from Lightricks runs the LoRA on an A100 and on
  a 24 GB RTX 4090, with the same scores as the Python route. See [ComfyUI](#comfyui).
- **22 Dec 2026** First release, v0.1: the dataset, the LoRA weights, a comparison with Lightricks Restore and with a
  model trained on VFHQ, and every log and seed you need to repeat it.

## Contents

- [Highlights](#highlights)
  - [How is this different from Lightricks Restore?](#how-is-this-different-from-lightricks-restore)
- [Quick start: restore a video](#quick-start-restore-a-video)
  - [What hardware do I need?](#what-hardware-do-i-need)
  - [Restore a whole video](#restore-a-whole-video)
  - [ComfyUI](#comfyui)
  - [Which file do I download?](#which-file-do-i-download)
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

- **Made for faces.** The official IC-LoRAs for LTX-2.5 are general tools. The closest one, Restore, is built for
  black and white archive film. This one is trained only on face closeups with modern damage: H.264 and JPEG
  compression, downscaling, blur and sensor noise.
- **Better on faces than the official Restore LoRA and a model trained on VFHQ.** On 34 unseen test clips it cuts
  perceptual error (LPIPS) by 62% from the input, 23% against Lightricks Restore and 28% against KEEP (trained on
  VFHQ), keeps identity, and flickers less. See [Results](#results).
- **Clean data, on Hugging Face.** [1,845 clips](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs)
  from 326 YouTube channels, CC BY only, with credits for every channel. Every channel was checked by eye for
  reuploads. No VFHQ, CelebV-HQ or other noncommercial data, so the weights can be released under the LTX-2.x
  Community License.
- **Reproducible.** Data build, filters, training and evaluation are scripted, with seeds, pinned commits and logs
  for every step.

### How is this different from Lightricks Restore?

[Lightricks Restore](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Restore) is the closest official
IC-LoRA. It is a general tool for old film. This one is a specialist for modern faces.

| | Lightricks Restore | This LoRA |
| --- | --- | --- |
| Made for | black and white archive film | modern face video: phones, webcams, YouTube, video calls |
| Damage it fixes | film grain, scratches, fading, and it adds colour | compression (H.264, JPEG), downscaling, blur, sensor noise |
| Trained on | 151 archive film pairs | 1,729 face closeups, 2 degraded copies of each |
| Colour | changes it, since it was trained to colourise | keeps the original colour |
| Faces | its card warns they "can read slightly beautified" | identity stays at or above the input |
| LPIPS on our 40 test clips, lower is better | 0.150 | **0.114** |

For black and white or archive film, use Restore. The test clips use the kind of damage this LoRA was trained on,
which favours it. See [Results](#results).

## Quick start: restore a video

There are two ways to run it:

| | `restore` command | ComfyUI |
| --- | --- | --- |
| Input | any video | one 512x512 clip of a face, 49 frames |
| Finds, crops and pastes back the faces | yes, up to 4 per shot | no, you crop each face yourself |
| Tested on | RTX 4060 Ti 16 GB, A100 80 GB | RTX 4060 Ti 16 GB, RTX 4090 24 GB, A100 80 GB |
| Speed per 2 seconds of one face | 93 s (4060 Ti, fp8), 60 s (A100) | 54 to 107 s (4060 Ti), 15 s (4090) |

### What hardware do I need?

A 16 GB graphics card runs every option below. System RAM decides which one to use. All were tested on an
RTX 4060 Ti 16 GB with the same test clips:

| Route | Version | Download | Peak RAM | Time per 2 s clip | Quality (LPIPS ↓) |
| --- | --- | --- | --- | --- | --- |
| ComfyUI | [GGUF Q4](comfyui/ltx-2.5-face-restore-gguf.json) | 42 GB | 25 GB | 85 s | 0.062 |
| ComfyUI | [int8](comfyui/ltx-2.5-face-restore-int8.json) | 50 GB | 42 GB | 68 s | 0.061 |
| ComfyUI | [full size](comfyui/ltx-2.5-face-restore.json) | 82 GB | 72 GB | 54 s | 0.061 |
| `restore` | `--quantization fp8-cast` | 75 GB | 25 GB | 93 s per face | same as full size |
| `restore` | full size | 75 GB | 40 GB | 133 s per face | |

- **Pick the smallest version that fits your RAM.** Quality is the same for all of them. Smaller was not faster on
  this card.
- **The `restore` command used only 8.4 GB of GPU memory**, because the weights stream from RAM. Smaller cards may
  work but were not tried.
- RAM is the measured peak. Have a few GB more free than that. Machines with less RAM were not tried.
- Details: [results/lowmem-check](results/lowmem-check) and [results/multi-face-check](results/multi-face-check).

### Restore a whole video

**1. Accept the terms** on [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and on
[this LoRA](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora). Both approve you instantly
([why this LoRA asks](#license)). Then log in:

```bash
pip install -U huggingface_hub
hf auth login
```

**2. Install the Lightricks pipelines and this package:**

```bash
git clone https://github.com/Lightricks/LTX-2
cd LTX-2
git checkout c3a7efb
# LTX-2 lists an optional natten extra whose package index is down, which stops uv sync. Drop it:
curl -fsSLO https://raw.githubusercontent.com/JonathanColetti/ltx-face-restore/main/scripts/drop_natten.py
python3 drop_natten.py packages/ltx-core/pyproject.toml
uv sync
uv pip install git+https://github.com/JonathanColetti/ltx-face-restore
```

**3. Download the models** into `models` (about 75 GB):

```bash
hf download Lightricks/LTX-2.5 --local-dir models \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
hf download JonathanColetti/ltx-face-restore-ic-lora ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors --local-dir models
```

**4. Check which faces it will restore.** This draws the face crops on your video, in seconds and without a GPU:

```bash
uv run ltx-face-restore restore my_video.mp4 crops.mp4 --show-crops
```

**5. Restore it:**

```bash
uv run ltx-face-restore restore my_video.mp4 restored.mp4 --models models --lora models/ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors
```

With less than 48 GB of RAM, add `--quantization fp8-cast`. It cuts peak RAM from 40 GB to 25 GB at the same quality.

Good to know:

- **Every face, up to 4 per shot.** It splits the video at scene cuts and follows each face through the shot. A face
  is restored when it is found in at least half the frames and is at least 0.4 times the size of the largest one
  (`--max-faces` and `--min-face-ratio` change this). Each face is restored on its own, so two faces take about twice
  as long. Where two crops overlap, each pixel goes to the nearer face.
- **Low resolution video:** add `--scale auto`. The output is then enlarged until the face reaches the 512 px the
  model works at (at most 4x, and at most 3840 px wide), so the restored detail is kept. Only the face gets new
  detail. The rest of the frame is enlarged with ordinary resizing. Without it, the output keeps your resolution and
  a 360p video gets cleaner but not much sharper. You can also give a number, such as `--scale 2`.
- **Tested end to end** with v0.1, on test clips inside full frames and on a real 360p video. It scores a little
  below running the LoRA on face clips directly. See [results/restore-check](results/restore-check). The
  `--scale` option was checked the same way, also with v0.1: [results/upscale-check](results/upscale-check).
  Several faces were checked with v0.2 on a 16 GB card: [results/multi-face-check](results/multi-face-check).

### ComfyUI

**1. Accept the terms** on [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and on
[this LoRA](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora). Both approve you instantly
([why this LoRA asks](#license)). Then log in:

```bash
pip install -U huggingface_hub
hf auth login
```

**2. Install ComfyUI and the LTX nodes.** Skip this if you already have both.

```bash
git clone https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
git clone https://github.com/Lightricks/ComfyUI-LTXVideo custom_nodes/ComfyUI-LTXVideo
pip install -r custom_nodes/ComfyUI-LTXVideo/requirements.txt
```

Tested with ComfyUI `908b255` and ComfyUI-LTXVideo `ced6bad`.

**3. Download the models and the workflow** from inside the `ComfyUI` folder (about 80 GB):

```bash
hf download Lightricks/LTX-2.5 --local-dir models \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
hf download Comfy-Org/gemma-4 text_encoders/gemma4_e2b_it_bf16.safetensors --local-dir models
hf download JonathanColetti/ltx-face-restore-ic-lora ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors --local-dir models/loras
hf download JonathanColetti/ltx-face-restore-ic-lora comfyui/ltx-2.5-face-restore.json --local-dir .
```

**Less RAM?** Use a smaller version ([which one](#what-hardware-do-i-need)). Download it in place of the
`diffusion_models` and `text_encoders/gemma4-12b` files above, keeping the rest.

For int8 (42 GB of RAM):

```bash
hf download Lightricks/LTX-2.5 --local-dir models \
  diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
hf download JonathanColetti/ltx-face-restore-ic-lora comfyui/ltx-2.5-face-restore-int8.json --local-dir .
```

For GGUF Q4 (25 GB of RAM), which also needs the ComfyUI-GGUF nodes:

```bash
git clone https://github.com/city96/ComfyUI-GGUF custom_nodes/ComfyUI-GGUF
pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt
hf download Lightricks/LTX-2.5 --local-dir models text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
hf download unsloth/LTX-2.5-GGUF distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf --local-dir models
mkdir -p models/diffusion_models && mv models/distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf models/diffusion_models/
hf download JonathanColetti/ltx-face-restore-ic-lora comfyui/ltx-2.5-face-restore-gguf.json --local-dir .
```

On a 16 GB card, start ComfyUI with `python main.py --reserve-vram 2` for GGUF. Without it the last step ran out of
GPU memory in testing.

**4. Crop your video to the face.** The LoRA expects a square clip around one face: 512x512 pixels, 49 frames.
Set `crop=size:size:left:top` to a square around the face, in pixels of your video:

```bash
ffmpeg -i my_video.mp4 -vf "crop=600:600:340:60,scale=512:512,fps=25" -frames:v 49 \
  -c:v libx264 -pix_fmt yuv420p input/face_512.mp4
```

Or skip this: the [`restore` command](#restore-a-whole-video) finds and crops the face for you.

**5. Run it.**

```bash
python main.py
```

Open http://127.0.0.1:8188, drag `comfyui/ltx-2.5-face-restore.json` (or the int8 or GGUF file) into the window, pick `face_512.mp4` in
**Load Video** and press **Run**. The result shows up in **Save Video** and in `ComfyUI/output/`. On an RTX 4090
the first run takes about 85 seconds while the models load, then about 15 seconds per clip.

> [!NOTE]
> This is not a standalone model. It runs on top of LTX-2.5 and restores the clip you give it. It does not make
> video from text alone.

#### Or edit the original Lightricks workflow

Open [`LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/master/example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json)
from ComfyUI-LTXVideo and change these settings (the file in this repo is exactly this):

| Where | Setting | Change |
| --- | --- | --- |
| **Load Models** | IC-LoRA (Deblur by default) | this LoRA, strength 1.0 |
| **Input Parameters** | use image input | **off** (it is on by default and feeds the Load Image still into the video) |
| **Input Parameters** | enhance positive prompt | leave off |
| **Source Video** (open the subgraph) | Resize Image/Mask, shorter side | **512** instead of 544, the training size |
| **Prompt (positive)** | text | the training caption (`CAPTION` under [Python](#python)) |
| **Sampler** | noise seed | 0, the evaluation seed (optional) |
| **Load Image** | image | any image file (it is not used), or replace the node with **Empty Image**: it runs even with use image input off, and fails if its file is missing |

- **Test either route:** [`scripts/run_comfyui_check.sh`](scripts/run_comfyui_check.sh) loads the workflow in the
  ComfyUI frontend on a fresh GPU machine, runs test clips and scores them.
- **How the workflow file is made:** [`scripts/make_comfyui_workflow.py`](scripts/make_comfyui_workflow.py) builds
  it from the Lightricks file. It is under the LTX-2 Community License. See [`comfyui/`](comfyui).

### Which file do I download?

The main branch of the [model repo](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora) holds only
what you need:

| File | What |
| --- | --- |
| `ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors` | The LoRA, v0.2 (step 3000, 1.3 GB, ComfyUI format) |
| `comfyui/ltx-2.5-face-restore.json` | The ComfyUI workflow, ready to use (also in the GitHub repo) |
| `comfyui/ltx-2.5-face-restore-int8.json`, `-gguf.json` | The same workflow for the smaller LTX-2.5 versions |

Checkpoints, evaluation videos, training logs and the outputs of every check are on the
[`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs), so a full download of main stays at 1.3 GB.

### Python

This is the code path [`scripts/evaluate.py`](scripts/evaluate.py) runs, and the one the results table comes from.
Install the Lightricks pipelines and download the models (after accepting the terms, as in step 1 above):

```bash
git clone https://github.com/Lightricks/LTX-2
cd LTX-2
git checkout c3a7efb
# LTX-2 lists an optional natten extra whose package index is down, which stops uv sync. Drop it:
curl -fsSLO https://raw.githubusercontent.com/JonathanColetti/ltx-face-restore/main/scripts/drop_natten.py
python3 drop_natten.py packages/ltx-core/pyproject.toml
uv sync
hf download Lightricks/LTX-2.5 --local-dir models \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
hf download JonathanColetti/ltx-face-restore-ic-lora ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors --local-dir .
uv pip install git+https://github.com/JonathanColetti/ltx-face-restore
```

Then put your face clip from step 4 next to it as `face_512.mp4`, save this as `restore.py` and run
`uv run python restore.py`. It writes `restored.mp4`.

```python
from pathlib import Path

import numpy as np
import torch
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import OffloadMode

from ltx_face_restore.video import write_video  # H.264, plays in browsers. Needs ffmpeg on your PATH

# The prompt every training pair used
CAPTION = (
    "A close-up video of a person's face, restored to sharp, natural, high quality detail with clean skin texture, "
    "clear eyes and teeth, keeping the same identity, expression and motion."
)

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
        LoraPathStrengthAndSDOps("ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors", 1.0, LTXV_LORA_COMFY_RENAMING_MAP)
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
    video = torch.cat([chunk.float().cpu() for chunk in result.video])  # RGB frames in [0, 1]

frames = np.ascontiguousarray((video.clamp(0, 1) * 255).round().to(torch.uint8).numpy()[..., ::-1])  # to BGR
write_video(Path("restored.mp4"), frames, 25.0)
```

### Recommended settings and hardware

| Setting | Value | Why |
| --- | --- | --- |
| Base model | LTX-2.5 22B **distilled**, bf16, int8, GGUF Q4 or Q5 | bf16 is what the evaluation used. The smaller versions score the same ([lowmem-check](results/lowmem-check)). IC-LoRA pipelines only run on the distilled model |
| Resolution | 512x512 face crop | The training resolution |
| Frames | 49 (any 8k + 1 works) | The training length |
| Steps | 8 (`DISTILLED_SIGMA_VALUES`), one stage | Distilled schedule |
| LoRA strength | 1.0 | Evaluated value |
| Reference strength | 1.0 | Evaluated value |
| Seed | 0 | Evaluation seed |

| Hardware | Status | Speed per 49-frame clip | Notes |
| --- | --- | --- | --- |
| RTX 4060 Ti 16 GB, ComfyUI | Tested | 54 to 107 s, by version | Full size peaked at 72 GB of RAM, GGUF Q4 at 25 GB |
| RTX 4060 Ti 16 GB, `restore` command | Tested | ~93 s per face with fp8-cast | 25 GB of RAM with fp8-cast, 40 GB without |
| RTX 4090 24 GB, ComfyUI | Tested | ~15 s (first clip ~85 s) | Needs lots of system RAM: peaked at 71 GB |
| A100 80 GB, ComfyUI | Tested | ~18 s (first clip ~60 s) | |
| A100 80 GB, Python | Tested | ~95 s | Needs CPU offload, or it runs out of memory |
| A100 80 GB, `restore` command | Tested | ~60 s per 49 frames | 7.3 GB of GPU memory with CPU offload |
| H100 80 GB | Not tested | | Expected to work, faster |
| Under 16 GB VRAM or under 32 GB RAM | Not tested | | The `restore` command used 8.4 GB of GPU memory, so it may work. Reports welcome |

Linux, Windows and macOS make no difference to the weights: anything that runs LTX-2.5 can load them.

## Results

Which test clips:

| Set | Clips | Channels | Used for |
| --- | --- | --- | --- |
| Test split of dataset v2 | 55 | 11 | none of these channels appear in training |
| Scored by `train_on_gpu.sh` | the first 40 | 9 | the v0.2 run: [results/v0.2](results/v0.2) |
| Also scored by KEEP | 34 of those 40 | 8 | the chart and the table below, so every method sees the same clips |

Each clip is degraded once with seed 0. 512x512, 49 frames, distilled LTX-2.5, 8 steps, one A100 80 GB.

![Results on 34 unseen test clips: ours has the lowest LPIPS (0.107), the highest identity (0.931) and the lowest flicker (3.11)](docs/images/results-chart.png)

| Method | Trained on | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Degraded input | | 29.20 | 0.832 | 0.281 | 0.925 | 3.96 |
| [KEEP](https://github.com/jnjaby/KEEP) (ECCV 2024) | VFHQ | 28.72 | 0.850 | 0.149 | 0.838 | 4.06 |
| [Lightricks Restore IC-LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Restore) | 151 archive film pairs | 26.55 | 0.842 | 0.139 | 0.908 | 3.42 |
| Ours, v0.1 | dataset v1 (this repo) | **29.50** | **0.875** | 0.113 | **0.931** | **3.08** |
| **Ours, v0.2** | dataset v2 (this repo) | 29.44 | **0.875** | **0.107** | **0.931** | 3.11 |

- **LPIPS** (perceptual distance to the clean clip) drops by 62% from the input, and is 23% lower than Restore.
- **Identity** is SFace cosine similarity to the clean face. Ours keeps it at or slightly above the input, while
  Restore lowers it, as its model card warns ("faces can read slightly beautified").
- **PSNR** barely moves: a generative model invents plausible detail rather than the exact pixels, and PSNR
  penalises that. Restore drops mostly because it shifts colour and contrast. It was trained to colourise black
  and white archive film.
- **Flicker** compares how much each frame changes from the one before, in the output and in the clean clip.

> [!NOTE]
> The test damage is synthetic and drawn from the same ranges as training, which favours this LoRA. Restore was
> built for a different job. Scores for every clip, the config and the environment are in
> [results/v0.2](results/v0.2), which also scores all 40 v2 test clips without KEEP. The order is the same there.

**v0.2 against v0.1.** About the same. On the 40 v2 test clips, v0.2 has lower LPIPS on 26 and v0.1 flickers less
on 30. The mean gaps are small: 0.006 in LPIPS, 0.04 in flicker, 0.07 dB in PSNR.

### ComfyUI gives the same results

Run with v0.1. The first 10 test clips were restored again through the Lightricks ComfyUI workflow
([`scripts/run_comfyui_check.sh`](scripts/run_comfyui_check.sh), settings as in [ComfyUI](#comfyui)) and scored
with the same code:

| Same 10 clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.10 | 0.847 | 0.228 | 0.920 | 3.41 |
| v0.1, Python route | 30.16 | 0.891 | 0.080 | 0.929 | 2.42 |
| v0.1, ComfyUI | 30.17 | 0.902 | 0.068 | 0.930 | 2.43 |

- **ComfyUI scored slightly better** on LPIPS for all 10 clips. We have not pinned down why. The two routes use
  different noise, and ComfyUI used the clip at its own 30 fps where the Python evaluation passed 25.
- **Small sample:** these 10 clips come from 2 of the 12 test channels of dataset v1.
- Details, timings and memory: [results/comfyui-check](results/comfyui-check).

### Compared with a model trained on VFHQ

VFHQ is for noncommercial use only, so it is not in the training data. Instead, [KEEP](https://github.com/jnjaby/KEEP), a video
face restoration model trained on VFHQ, was run on the same test clips (evaluation only: its weights and outputs
are not redistributed).

| Same 34 clips | KEEP (trained on VFHQ) | Ours, v0.2 |
| --- | --- | --- |
| LPIPS ↓ | 0.149 | **0.107** |
| Identity ↑ | 0.838, below the input (0.925) | **0.931** |
| Flicker ↓ | 4.06, above the input (3.96) | **3.11** |

- **KEEP sharpens but changes faces.** It sometimes removes thin details such as rimless glasses.
- **Not a perfect match.** KEEP is a 4x super resolution model, and the test damage uses the recipe from this repo,
  not the VFHQ one. KEEP is also far smaller: 45 s per clip on an RTX 4090, including loading its models for every clip.
- **How it was run:** [`scripts/run_keep_baseline.sh`](scripts/run_keep_baseline.sh), in the KEEP mode for real
  footage (detect, align, restore, paste back, Real-ESRGAN background). Scores: [results/keep-vfhq](results/keep-vfhq).

| The data | VFHQ | This dataset |
| --- | --- | --- |
| Clips | 16,827 | 1,845 |
| Face crop size | 700 to 1,000 px | median 990 px |
| Filters | scene cuts, face size, sharpness, one face | the same, plus licence, motion, realness, colour |
| License | noncommercial only | CC BY, so the weights can be released |

![Test clips: degraded input, Lightricks Restore, ours (v0.2), original](docs/images/test-comparison.jpg)

*Unseen test clips, middle frame. Columns: degraded input, Lightricks Restore, ours (v0.2), original.
Ours keeps the original colour and brings back glasses, beard and eyes. Under the heaviest damage (top row) it can
get small details of expression wrong, such as the shape of the mouth.*

![Validation clip at step 0 and step 3000](docs/images/validation-progress.jpg)

*Validation clip during v0.2 training. Columns: degraded input, step 0, step 3000, original.*

**Credits.** The pictures on this page and the videos in the
[model repo](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora) use clips from these YouTube videos,
each shared by its creator under the [Creative Commons Attribution license (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0/).
The clips were cut, cropped, resized, degraded on purpose and run through the models shown, so they differ from the
originals. The creators do not endorse this project.

| Video | Creator | Used in |
| --- | --- | --- |
| [FRENCH MUSLIM FOOTBALLER REFUSES TO HOLD ALCOHOL](https://www.youtube.com/watch?v=3nJexBvb5UY) | Smile 2 Jannah | demo, test comparison, evaluation and ComfyUI samples, restore, low memory and multi face checks |
| [Tamil speaking countries in world! ThamizhQ](https://www.youtube.com/watch?v=7UQMqOkGD8M) | WHY | demo, test comparison, evaluation samples, restore and multi face checks |
| [Why Is Pyrocynical Wearing Makeup?](https://www.youtube.com/watch?v=1rxyrZUtm_g) | Cold Ones Clips | validation picture and training samples |
| [2016 Decided: Post election analysis panel](https://www.youtube.com/watch?v=KqygzQmEuhA) | Ford School of Public Policy | restore, upscale and multi face checks |
| [Carnivore Diet: Crazy delicious, or just plain crazy? Ep47](https://www.youtube.com/watch?v=SmtJ5Cy4jCM) | The Dr. Gundry Podcast | upscale and multi face checks |
| [Botox in a bottle? I put Revox Line Relaxer to the test](https://www.youtube.com/watch?v=Ec_lQgZ9wlg) | The Honest Channel, found through [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) | real footage in the restore and upscale checks |

If you appear in one of these and want it removed, open an issue and it will be taken down.

### Training run (v0.2)

| | |
| --- | --- |
| Data | dataset v2: 1,729 training clips, 2 degraded copies of each. 61 validation and 55 test clips, split by channel |
| LoRA | rank 128, alpha 128 |
| Optimiser | AdamW, learning rate 0.0001 with cosine decay, batch 1 |
| Steps | 3,000, seed 42, clips of 512x512 x 49 frames |
| GPU | 1x A100 PCIe 80 GB on vast.ai, about 3.6 s per step |
| Time | 48 min preprocessing, 3 h training with validation, 2 h 24 min evaluation |
| Cost | about $7 for this run, and about $40 for the whole project, including v0.1, data building, smoke tests and every check |

## FAQ and troubleshooting

**It loads but nothing happens, or the output ignores my video.**
It is an IC-LoRA, so pass the degraded video as the **reference** (`video_conditioning` in Python, the IC-LoRA guide
node in ComfyUI). Loaded like a normal LoRA in a text to video graph, it does nothing useful.

**ComfyUI: the output drifts toward a still image, or Load Image fails.**
Use the [workflow in this repo](comfyui/ltx-2.5-face-restore.json), which avoids both. In the original, turn
off **use image input** (on **Input Parameters**), and give **Load Image** any image or swap it for **Empty Image**:
it runs even when unused.

**Can I use it without LTX-2.5?**
No. It is an adapter for the LTX-2.5 22B distilled model only, not LTX-2.3, LTX-2 or other video models.

**Out of memory.**
Usually system RAM, not the graphics card. Use a smaller version: the int8 or GGUF workflow in ComfyUI, or
`--quantization fp8-cast` with the `restore` command ([which one](#what-hardware-do-i-need)). If the GPU runs out
during the last step in ComfyUI, start it with `--reserve-vram 2`. In Python, use `OffloadMode.CPU`, which even 80 GB
cards need. Either way, keep clips at 512x512 and 49 frames.

**My video is a full frame, not a face crop.**
Use the [`restore` command](#restore-a-whole-video). It finds the face, restores it and pastes it back.

**Can it restore several people at once?**
Yes, with the `restore` command: every face in a shot, up to 4 by default (`--max-faces`). In ComfyUI you crop and
run each face yourself.

**Does it work with fp8, int8 or GGUF versions of LTX-2.5?**
Yes. The same LoRA file loads on top of them. int8, GGUF Q4 and GGUF Q5 were tested in ComfyUI and fp8-cast in the
`restore` command, all at the same quality as bf16. See [What hardware do I need?](#what-hardware-do-i-need)

**Will there be an LTX-2.3 version?**
Not yet. Open an issue if you need one, or retrain with [the reproduce scripts](docs/reproduce.md).

**Does it work on black and white footage, or on children?**
Unknown: both were filtered out of training. For archive film, the Lightricks Restore LoRA is the better fit.

**I am in the dataset and want to be removed.**
Open an issue here or a discussion on the dataset page with the video ID. The clip is removed in the next version.

## Dataset

[`JonathanColetti/ltx-face-restore-pairs`](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs)
holds the clean clips, the degraded/clean training pairs, `CREDITS.md` for every source channel, and the build logs.

Every training clip comes from a source whose license allows the trained weights to be released publicly under
the LTX-2.x Community License, which permits commercial use. Noncommercial datasets such as VFHQ and CelebV-HQ
are not used, even for experiments.

| Source | License | Status |
| --- | --- | --- |
| [TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH) video list | Videos CC BY 3.0, list MIT | Used in the first run: 2,899 video IDs, about half still online at 1080p and CC BY |
| CC BY YouTube videos from [PleIAs/YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) | CC BY | Script ready, 14k candidate IDs. Paused to stay under the YouTube rate limits |
| Our own 4K recordings | Owned, with a signed [release](docs/release-form.md) | Optional, for later versions |
| [Microsoft VCD2](https://github.com/microsoft/VCD) | CDLA-Permissive-2.0, consented participants | Optional, for later versions |

Checked and not used:

- [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo): CC BY, but every sampled video is 360p,
  too small for 512 px faces.
- THVD: hosts only a CSV and sells the videos.
- TalkingCelebs, CelebV-HQ and VFHQ: noncommercial only.

`scripts/build_dataset.py` downloads a 3-minute section of each video and curates it in parallel, backing off when
YouTube asks for a bot check. `scripts/finalize_dataset.py` then keeps a clip only if it passes every filter below,
each checked by eye on contact sheets of the pilot data:

| Filter | Threshold | Drops |
| --- | --- | --- |
| License (yt-dlp metadata) | CC BY only | NonCommercial, ShareAlike, NoDerivs, standard YouTube license |
| Face crop | at least 512 px | Anything that would need upscaling |
| Face sharpness (Laplacian variance at 256 px) | at least 60 | Soft, out of focus or heavily compressed faces |
| Real motion (what is left after a similarity warp) | at least 5 | Slideshows and pans over still photos |
| CLIP score for "a photo of a real person" | at least 0.5 | Cartoons, anime, game footage, posters, apparent young children |
| Colourfulness (Hasler and Suesstrunk) | at least 5 | Black and white footage |
| Clips per channel | at most 15 | One channel dominating the data |

- **Splits by channel:** no person in the test or validation splits appears in training.
- **Audited for reuploads:** a CC BY label only counts if the uploader owns the footage. Every channel was checked
  by eye, and 78 clips of TV, sport, film and celebrity footage were removed in dataset v2. See
  [results/dataset-audit](results/dataset-audit).
- **Size:** 1,845 clips, against 16,827 in VFHQ. IC-LoRAs need far less data than training from scratch. The
  Lightricks Restore IC-LoRA used 151 pairs.

> [!WARNING]
> Downloading from YouTube is against the YouTube terms of service, even for CC BY videos, and licenses on YouTube
> are set by uploaders. Keep each `.info.json`: it records the license at download time.

## Train your own

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/JonathanColetti/ltx-face-restore.git
cd ltx-face-restore
uv sync
```

IC-LoRA (in context LoRA) learns to turn one video into another from pairs: a **reference** clip the model conditions on,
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

**3. Check the degradation on one clip.** This writes a side by side video, clean on the left and degraded on the
right:

```bash
uv run ltx-face-restore preview data/curated/clips/<clip>.mp4 preview.mp4 --seed 3
```

**4. Build the training pairs:**

```bash
uv run ltx-face-restore make-pairs data/curated/clips data/release/pairs/train --copies 2 --seed 0
```

```text
data/release/pairs/train/
├── clean/<clip>_w<i>.mp4            512x512, 49-frame target clips
├── reference/<clip>_w<i>_d<k>.mp4   degraded copies of each target
├── dataset.jsonl                    {"video", "reference_video", "caption"} per pair
└── degradations.jsonl               parameters used for each reference clip
```

`make-pairs` also accepts folders of frames, and options for `--size` (divisible by 32), `--num-frames` (8k + 1),
`--caption`, and `--captions captions.json` for a caption on each clip.

**5. Make validation and test pairs** from source videos you held out of training, ideally from other channels.
Curate each set into its own folder first, then:

```bash
uv run ltx-face-restore make-pairs data/curated_val/clips data/release/pairs/val --copies 1 --seed 1
uv run ltx-face-restore make-pairs data/curated_test/clips data/release/pairs/test --copies 1 --seed 2
```

**6. Train and evaluate** on one 80 GB GPU (H100 or A100), logged in to Hugging Face with access to LTX-2.5:

```bash
WORK=$PWD/work DATA=$PWD/data/release scripts/train_on_gpu.sh
```

[`scripts/train_on_gpu.sh`](scripts/train_on_gpu.sh) does every step:

| Step | What it does |
| --- | --- |
| Trainer | clones LTX-2 at the pinned commit and drops its natten extra |
| Models | downloads LTX-2.5 into `$WORK/models` |
| Config | fills in the paths of [`configs/face_restore_ic_lora.yaml`](configs/face_restore_ic_lora.yaml) and the first 4 validation clips |
| Train | runs the ltx-trainer `preprocess.py` and `train.py` |
| Evaluate | scores the test split with [`scripts/evaluate.py`](scripts/evaluate.py) |

Add `STEPS=20` for a quick smoke test. To run the trainer yourself, copy the commands from the script. The config
has `${MODELS}`, `${WORK}`, `${DATA}` and `${VAL_0}` to `${VAL_3}` placeholders that it fills in first. With
`quantization: "int8-quanto"` the trainer fits in about 32 GB.

#### Python API for the degradation and pair builder

```python
from pathlib import Path

import numpy as np

from ltx_face_restore import DegradationRanges, PairsConfig, degrade_frame, make_pairs, sample_params

rng = np.random.default_rng(0)
params = sample_params(rng, DegradationRanges(downscale=(2.0, 8.0)))
degraded = degrade_frame(frame, params, rng)  # frame: uint8 HxWx3 BGR

make_pairs(Path("data/clean"), Path("data/pairs"), PairsConfig(copies=2, seed=0))
```

## Reproduce this release

[docs/reproduce.md](docs/reproduce.md) has every command, from the video ID list to the evaluation table. The
dataset build, training and evaluation each write their commits, package versions, seeds and stdout next to their
outputs, and those logs are uploaded with the dataset and the model.

### Releasing the dataset

- **On Hugging Face:** the clips, `manifest.jsonl` (video IDs, frame ranges, crop boxes),
  `CREDITS.md` and build logs, so anyone can also rebuild the clips themselves.
- **CC BY** allows sharing the processed clips with credit. Removal requests go through an issue.
- **Our own recordings** are shared only when the person ticked the dataset box on their release form.

## Roadmap

- [x] Temporally consistent degradation pipeline and pair builder
- [x] Face curation with license checks, dataset build, quality filters and splits by channel
- [x] First training run, compared with Lightricks Restore and a model trained on VFHQ
- [x] Dataset audit for reuploaded footage, and v0.2 retrained without it
- [x] Weights, logs and dataset on Hugging Face
- [x] Test the LoRA in the Lightricks ComfyUI workflow (A100 and RTX 4090)
- [x] A ComfyUI workflow with these settings already applied
- [x] A `restore` command for whole videos, tested on an A100
- [ ] Evaluation on real (not synthetic) low quality footage, and on more test channels
- [x] `--scale` to enlarge low resolution video, so the restored face keeps its detail
- [x] More than one face per shot
- [x] Smaller LTX-2.5 versions (int8, GGUF, fp8) tested on a 16 GB card
- [x] Public release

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
manipulated video as genuine, or to identify people. The use restrictions in the LTX-2.x Community License apply.

## License

- Code: [MIT](LICENSE).
- LoRA weights: a derivative of LTX-2.5, distributed under the
  [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), a copy of which ships with
  the weights. Its use restrictions (Section 4 and Attachment A) apply in full, and entities with annual revenue of
  $10M or more need a paid license from Lightricks, unless they use it for noncommercial purposes as the license
  defines them. Section 3.5 forbids passing a derivative to such an entity without that license, so the Hugging Face
  download asks you to confirm this first. Approval is instant and automatic, as on the Lightricks repos.
- ComfyUI workflow: a modified copy of the Lightricks workflow, under the LTX-2 Community License
  ([`comfyui/LICENSE-LTX-2`](comfyui/LICENSE-LTX-2)).
- Dataset: clips from CC BY videos, credited in `CREDITS.md`. The processed clips are shared under CC BY with the
  same credits.

## Acknowledgements

- [LTX-2](https://github.com/Lightricks/LTX-2) and its `ltx-trainer`, by Lightricks.
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) for face detection.
- Curation filters follow VFHQ (Xie et al., CVPR Workshops 2022). Source lists come from TalkingHead-1KH (Wang et
  al., CVPR 2021) and YouTube-Commons. Every source video is credited in `CREDITS.md` in the dataset.
- [KEEP](https://github.com/jnjaby/KEEP) (Feng et al., ECCV 2024), run for evaluation only under its S-Lab License.
  Its weights and outputs are not redistributed. This README follows the layout of the KEEP README.

## Citation

If this is useful in your work, use the **Cite this repository** button on GitHub, which reads
[CITATION.cff](CITATION.cff).
