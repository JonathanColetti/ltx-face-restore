<!--
Template for the Hugging Face model card. Do not edit README.md on Hugging Face by hand: run
    uv run python scripts/make_model_card.py --output model-card.md
Each "README: <heading>" comment is replaced by that section of the GitHub README, with its links and pictures
pointed at GitHub and at the assets/ folder of the model repo. Everything else here is only on Hugging Face.
-->
---
license: other
license_name: ltx-2.x-community-license-agreement
license_link: LICENSE
base_model: Lightricks/LTX-2.5
base_model_relation: adapter
pipeline_tag: video-to-video
datasets:
- JonathanColetti/ltx-face-restore-pairs
tags:
- lora
- ic-lora
- ltx-video
- ltx-2.5
- face-restoration
- video-restoration
- video-to-video
extra_gated_heading: Accept the LTX-2.x Community License to access this LoRA
extra_gated_description: >-
  This LoRA is a derivative of LTX-2.5. Access is approved automatically and instantly once you tick both boxes.
  Hugging Face shares your username and email with the repo owner. They are used only for license and takedown
  questions.
extra_gated_prompt: >-
  These weights are distributed under the
  [LTX-2.x Community License](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/blob/main/LICENSE).
  Its use restrictions (Section 4 and Attachment A) apply in full.
  Under Section 3.5, a Commercial Entity (annual revenue of $10M or more, as defined in Section 2) needs a paid
  license from Lightricks (licensing@ltx.io), unless it uses the model for noncommercial purposes as the license
  defines them.
extra_gated_fields:
  I have read the license for this model (LICENSE, the LTX Community License for LTX-2 models) and agree to its terms and use restrictions: checkbox
  I am not acting for a Commercial Entity, or it has a paid license from Lightricks, or I will use this only for noncommercial purposes as the license defines them: checkbox
extra_gated_button_content: Agree and access
---

# LTX Face Restore (IC-LoRA for LTX-2.5)

An IC-LoRA for [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) that restores blurry, compressed or noisy face
video, keeping the same identity, expression and motion. Trained only on CC BY footage.
Code, data pipeline and training scripts are on [GitHub](https://github.com/JonathanColetti/ltx-face-restore).


<p>
  <a href="https://github.com/JonathanColetti/ltx-face-restore"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="Code on GitHub"></a>
  <a href="https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs"><img src="https://img.shields.io/badge/Dataset-1%2C845%20CC%20BY%20clips-FFD21E?logo=huggingface&logoColor=black" alt="Dataset on Hugging Face"></a>
  <a href="comfyui/ltx-2.5-face-restore.json"><img src="https://img.shields.io/badge/ComfyUI-workflow-2E6BE6" alt="ComfyUI workflow"></a>
  <a href="https://huggingface.co/Lightricks/LTX-2.5"><img src="https://img.shields.io/badge/LTX--2.5-IC--LoRA-7B3FE4" alt="LTX-2.5 IC-LoRA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/weights-LTX--2.x%20Community%20License-555555" alt="License"></a>
</p>

<video controls autoplay loop muted width="100%" src="https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/resolve/main/assets/demo.mp4"></video>

<sub>Test clips the model never saw in training. Left of each pair: the degraded input. Right: this LoRA. Credits are under [Results](#results).</sub>

## Contents

- [Highlights](#highlights)
  - [How is this different from Lightricks Restore?](#how-is-this-different-from-lightricks-restore)
- [Quick start: restore a video](#quick-start-restore-a-video) ([hardware](#what-hardware-do-i-need), [whole video](#restore-a-whole-video), [ComfyUI](#comfyui), [which file](#which-file-do-i-download), [Python](#python), [settings and hardware](#recommended-settings-and-hardware))
- [Results](#results)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Training data](#training-data) ([dataset on Hugging Face](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs)) · [Versions](#versions)
- [Responsible use](#responsible-use) · [License](#license) · [Citation](#citation)

<!-- README: Highlights -->

<!-- README: Quick start: restore a video -->

<!-- README: Results -->

<!-- README: FAQ and troubleshooting -->

## Training data

The dataset is on Hugging Face: **[JonathanColetti/ltx-face-restore-pairs](https://huggingface.co/datasets/JonathanColetti/ltx-face-restore-pairs)**.

| | |
| --- | --- |
| Clips | 1,845 clean 512x512 face clips, 49 frames each (dataset v2) |
| Sources | 326 YouTube channels, all CC BY, with credits for every channel in `CREDITS.md` |
| Audit | every channel checked by eye for reuploads. 78 clips of TV, sport, film and celebrity footage removed in v2 ([audit](https://github.com/JonathanColetti/ltx-face-restore/blob/main/results/dataset-audit)) |
| Filters | license, face size (at least 512 px), sharpness, real motion, realness (no cartoons, games, posters or apparent children), colour |
| Training pairs | 2 degraded copies of each clip: blur, resize, noise, JPEG, H.264, with one set of settings per clip |
| Splits | 1,729 train, 61 validation, 55 test, chosen by channel |

Building, training and evaluation are scripted in the [GitHub repo](https://github.com/JonathanColetti/ltx-face-restore).
See [docs/reproduce.md](https://github.com/JonathanColetti/ltx-face-restore/blob/main/docs/reproduce.md).

## Versions

| Version | Date | What changed |
| --- | --- | --- |
| v0.2 | 23 Dec 2026 | Retrained after a [manual channel audit](https://github.com/JonathanColetti/ltx-face-restore/tree/main/results/dataset-audit) removed 78 clips of third party footage (TV, sport, film), so every training clip was filmed by its uploader and shared under CC BY. Scores match v0.1 ([results](https://github.com/JonathanColetti/ltx-face-restore/tree/main/results/v0.2)) |
| v0.1 | 22 Dec 2026 | First release. Its weights were removed with the audited clips. Its logs and scores are on the [`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) under `v0.1/` |

<!-- README: Responsible use -->

## License

- Code: [MIT](https://github.com/JonathanColetti/ltx-face-restore/blob/main/LICENSE).
- LoRA weights: a derivative of LTX-2.5, distributed under the
  [LTX-2.x Community License](LICENSE), a copy of which is in this repo. Its use restrictions (Section 4 and Attachment A) apply in full, and entities with annual revenue of
  $10M or more need a paid license from Lightricks, unless they use it for noncommercial purposes as the license
  defines them. Section 3.5 forbids passing a derivative to such an entity without that license, so the Hugging Face
  download asks you to confirm this first. Approval is instant and automatic, as on the Lightricks repos.
- ComfyUI workflow: a modified copy of the Lightricks workflow, under the LTX-2 Community License
  ([`comfyui/LICENSE-LTX-2`](comfyui/LICENSE-LTX-2)).
- Dataset: clips from CC BY videos, credited in `CREDITS.md`. The processed clips are shared under CC BY with the
  same credits.

<!-- README: Acknowledgements -->

## Citation

```bibtex
@software{coletti2026ltxfacerestore,
  author = {Coletti, Jonathan},
  title = {LTX Face Restore: a face restoration IC-LoRA for LTX-2.5},
  year = {2026},
  url = {https://github.com/JonathanColetti/ltx-face-restore}
}
```
