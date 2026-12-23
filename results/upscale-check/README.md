# Upscale check: `restore --scale`

Tested on one A100 80 GB PCIe on vast.ai on 23 Dec 2026 with
[`scripts/run_restore_check.sh`](../../scripts/run_restore_check.sh) (`SCORED=0`), code at commit `61d0609`, LTX-2
at `c3a7efb`, with LoRA v0.1. Videos and full logs are on the [`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the model repo, under `upscale-check/`.

## Scored: test clips at 360p

Four unseen test clips were placed in a 1280x720 frame as in the [restore check](../restore-check), then the whole
video was shrunk to 640x360, so each face is about 256 px across. Each method had to bring it back to 1280x720,
and the first 49 frames of each clip were scored against the clean clips at full size.

| Same 4 clips, input at 360p | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Only enlarged (Lanczos) | 27.56 | 0.831 | 0.257 | 0.942 | 3.70 |
| Restored at 360p, then enlarged | 25.89 | 0.811 | 0.202 | 0.942 | 3.68 |
| Restored with `--scale 2` | 27.04 | 0.841 | **0.179** | **0.946** | **3.59** |

- **`--scale 2` is best on LPIPS for every one of the four clips,** and on identity and flicker overall.
- **Restoring at 360p and enlarging afterwards throws detail away:** the restored face is shrunk to fit the small
  frame, then blown up again.
- **PSNR is highest for plain enlarging,** as usual for blurry results. PSNR rewards an average guess, while
  restoration adds detail that is plausible but not exactly the original.

## Real footage

The same 8 seconds of a 360p FineVideo clip as in the restore check, restored with `--scale auto`. It picked 1.51x,
for a 968x544 output. Against the input enlarged the same way, the eyes, brows, teeth and hair edges are crisper and
the compression blocks are gone. The gain is clear but modest.

## Speed and memory

| | Frames | Time |
| --- | --- | --- |
| Real footage, `--scale auto` | 200 | 444 s |
| Real footage, no scaling | 200 | 453 s |
| Scored, `--scale 2` | 388 | 824 s |
| Scored, no scaling | 388 | 795 s |

Scaling costs almost nothing, because only the paste back and video writing work on bigger frames. Peak GPU memory
was 8.7 GB.

## Clips and credits

The four clips come from videos by Smile 2 Jannah, WHY, the Ford School of Public Policy and The Dr. Gundry Podcast,
and the real footage from The Honest Channel, all CC BY and credited with links in the main README under
[Results](../../README.md#results). The debate compilation used in the earlier restore check was left out
(`--exclude GKCxRcuLm8o`).

## Files

- `upscale-eval-summary.md`, `upscale-eval-results.jsonl`: scores from `evaluate.py`. Its `degraded` row is the
  original degraded clip at full size, before shrinking, so it is not one of the methods compared here.
- `upscale-meta.json`: where each clip was placed.
- `timings.txt`, `peak-memory.txt`, `logs-env.txt`: speed, GPU memory and versions.
