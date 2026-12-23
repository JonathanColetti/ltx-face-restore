# ComfyUI check

The released LoRA (`ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors`, step 3000) run through Lightricks'
`LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json` workflow by [`scripts/run_comfyui_check.sh`](../../scripts/run_comfyui_check.sh),
on 2026-12-23. The script loads the workflow in the ComfyUI frontend with a headless browser, exports the prompt the
frontend would queue, and changes only the settings the README's ComfyUI section lists: this LoRA at strength 1.0,
the clip as the source video, its caption as the prompt, "use image input" off, prompt enhancement off, the source
resized to 512 px, and seed 0. Results were scored with `scripts/evaluate.py --outputs`.

| Machine | Clips | Time per clip | Peak GPU memory | Peak ComfyUI process RAM |
| --- | --- | --- | --- | --- |
| [A100 SXM4 80 GB](a100) | first 10 test clips | 16–20 s (62 s for the first, which loads the models) | 70 GB | 71 GB |
| [RTX 4090 24 GB](rtx4090), 108 GB RAM | first 3 test clips | 14.5–16 s (85 s for the first) | 23.4 GB | 70 GB |
| [RTX 4090 24 GB](shipped-rtx4090), ready-made workflow | first 3 test clips | 14 s (49 s for the first) | 23.5 GB | 70 GB |

ComfyUI uses whatever VRAM is free and keeps the rest of the weights in system RAM, so peak GPU memory reflects the
card, not a requirement. The RAM figure is the server process's peak resident memory (VmHWM) and includes
memory-mapped model files; machines with less RAM were not tried.

Scores on the 10 A100 clips, next to the Python route (`results/first-run`, same clips):

| Same 10 clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.10 | 0.847 | 0.228 | 0.920 | 3.41 |
| Ours, step 3000, Python route | 30.16 | 0.891 | 0.080 | 0.929 | 2.42 |
| Ours, step 3000, ComfyUI | 30.17 | 0.902 | 0.068 | 0.930 | 2.43 |

The degraded-input rows are identical to the first run's, so both runs scored the same inputs and targets.

**Ready-made workflow.** [`shipped-rtx4090`](shipped-rtx4090) ran `comfyui/ltx-2.5-face-restore.json` with
`SHIPPED=1`: the script changed only the input video and stopped if any other setting was missing from the file.
Its per-clip scores are identical to the [`rtx4090`](rtx4090) run, which applied the same settings to Lightricks'
workflow by script, so the file is exactly that configuration. A first attempt failed: Load Image runs even with
"use image input" off and has no file to load, which is why the ready-made workflow uses a blank Empty Image.

Versions are in each `env.txt`: ComfyUI `908b255`, ComfyUI-LTXVideo `ced6bad`. `env.txt` names ltx-face-restore
`c6f88cb` because the check scripts were copied to the GPU machines before they were committed; the code that ran is
the version committed with this folder. Its `host RAM` line on the A100 is the whole vast.ai host, not the
instance. The exported prompt, logs, GPU memory traces and two sample outputs are on the [`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the
Hugging Face model repo, under `comfyui-check/`.
