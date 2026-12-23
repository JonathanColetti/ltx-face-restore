# Low memory check

The released LoRA (`ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors`) run in ComfyUI with smaller versions of
LTX-2.5, on one RTX 4060 Ti 16 GB on vast.ai, on 23 Dec 2026, with
[`scripts/run_comfyui_check.sh`](../../scripts/run_comfyui_check.sh) and `SHIPPED=1`. Each run used one of the
ready-made workflows in [`comfyui/`](../../comfyui) with only the input video changed, on the first 10 test clips.
Scores are from `scripts/evaluate.py --outputs`.

## Results

| Workflow | Models it loads | Download | Peak RAM | Peak GPU | Time per clip |
| --- | --- | --- | --- | --- | --- |
| [bf16](bf16), `ltx-2.5-face-restore.json` | full size | 82 GB | 72 GB | 15.8 GB | 54 s |
| [int8](int8), `ltx-2.5-face-restore-int8.json` | official Lightricks int8 | 50 GB | 42 GB | 15.9 GB | 68 s |
| [GGUF Q5](gguf-q5), `--gguf-quant Q5_K_M` | unsloth Q5_K_M and int8 text encoder | 44 GB | 29 GB | 15.7 GB | 100 to 107 s |
| [GGUF Q4](gguf-q4), `ltx-2.5-face-restore-gguf.json` | unsloth Q4_K_M and int8 text encoder | 42 GB | 25 GB | 15.7 GB | 82 to 91 s |

The first clip of each run took longer (105 to 148 s) because it loads the models.

| Same 10 clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.10 | 0.847 | 0.228 | 0.920 | 3.41 |
| bf16 | 30.15 | 0.907 | 0.0610 | 0.926 | 2.43 |
| int8 | 30.09 | 0.906 | 0.0611 | 0.925 | 2.43 |
| GGUF Q5 | 30.12 | 0.907 | 0.0617 | 0.926 | 2.43 |
| GGUF Q4 | 30.10 | 0.905 | 0.0619 | 0.927 | 2.44 |

- **Quality holds.** Every smaller version scores within 0.001 LPIPS and 0.06 dB PSNR of full size.
- **A 16 GB card runs all four.** ComfyUI fills the free VRAM and keeps the rest in system RAM, so GPU memory is
  always close to full. RAM is what changes: 72 GB for full size, 25 GB for GGUF Q4.
- **Smaller is not faster here.** Full size was the fastest on this card when the machine had RAM to spare. Pick
  the smallest version that fits your RAM.
- **GGUF needs `--reserve-vram 2`** on a 16 GB card. Without it the final video decode ran out of GPU memory. The
  first GGUF attempt also failed because the optional Lightricks API text encoders reject a `.gguf` model
  name, so the GGUF workflow mutes them.

Downloads are every file in the Model Links note of the workflow, including the LoRA, the VAEs and the 10 GB
prompt enhancer model, which is the same in all four. RAM is the peak resident memory of the ComfyUI process (VmHWM) and includes memory mapped model files. The machine had
194 GB available, so smaller machines were not tried. Treat the RAM column as what to have free, with some margin.

## Versions

ComfyUI `908b255`, ComfyUI-LTXVideo `ced6bad`, ComfyUI-GGUF `6ea2651` (each `env.txt`). The code was copied to the
machine without git, so `env.txt` shows `ltx-face-restore unknown`: it was commit `04c4314` plus the changes committed
with this folder. Model files:

| Version | Transformer | Text encoder |
| --- | --- | --- |
| bf16 | `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |
| int8 | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` |
| GGUF | `ltx-2.5-22b-distilled-Q4_K_M.gguf` or `Q5_K_M.gguf` from [unsloth/LTX-2.5-GGUF](https://huggingface.co/unsloth/LTX-2.5-GGUF) | int8, as above |

## Files

- `summary.md`, `summary.json`, `results.jsonl`: scores from `evaluate.py`.
- `timings.jsonl`, `peak-memory.txt`, `env.txt`: speed, memory and versions.

Exported prompts, ComfyUI logs, memory traces and two sample outputs per run are on the
[`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the model repo, under
`lowmem-check/`.
