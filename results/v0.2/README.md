# v0.2, retrained on the audited dataset, 2026-12-23

v0.2 is the same recipe as v0.1 (`results/first-run`) trained on dataset v2. Dataset v2 drops the 78 clips the
[dataset audit](../dataset-audit/README.md) found to show footage the uploader did not film. Everything else is the
same: LoRA rank 128, 3,000 steps, seed 42, 512x512x49.

## Scores

40 test clips from dataset v2. All four methods were scored in the same run, on the same degraded inputs.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 28.79 | 0.826 | 0.293 | 0.918 | 4.45 |
| Lightricks Restore | 26.08 | 0.838 | 0.150 | 0.903 | 4.02 |
| v0.1 (dataset v1) | **29.06** | **0.871** | 0.121 | **0.927** | **3.63** |
| **v0.2 (dataset v2)** | 28.99 | 0.870 | **0.114** | **0.927** | 3.66 |

**v0.2 and v0.1 are about the same.**

| Measure | v0.2 minus v0.1, mean | Clips where v0.2 is better |
| --- | --- | --- |
| LPIPS | 0.006 lower (better) | 26 of 40 |
| PSNR | 0.07 dB lower | 15 of 40 |
| SSIM | 0.001 lower | 14 of 40 |
| Identity | 0.0004 lower | 19 of 40 |
| Flicker | 0.04 higher | 10 of 40 |

v0.2 looks a little closer to the original by LPIPS and v0.1 is a little steadier. Running the same LoRA twice on
the same clips moves LPIPS by about 0.0015 per clip, so the LPIPS gap is real for these weights. A second training
seed could still move it either way.

**v0.2 beats Lightricks Restore** on LPIPS, PSNR and identity on all 40 clips, on SSIM on 39 and on flicker on 37.

## Against KEEP (VFHQ)

KEEP was scored on the v1 test clips (`results/keep-vfhq`). 34 of those 40 are still in the v2 test split. On those
34 clips (`shared-34-clips.json`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.20 | 0.832 | 0.281 | 0.925 | 3.96 |
| KEEP (VFHQ) | 28.72 | 0.850 | 0.149 | 0.838 | 4.06 |
| Lightricks Restore | 26.55 | 0.842 | 0.139 | 0.908 | 3.42 |
| v0.1 | **29.50** | **0.875** | 0.113 | **0.931** | **3.08** |
| **v0.2** | 29.44 | **0.875** | **0.107** | **0.931** | 3.11 |

The degraded inputs are the same files in both runs, so their scores match to the last digit.

## Run

| | |
| --- | --- |
| Data | dataset v2 at revision `e3d930ea27`: 1,729 train clips x 2 degraded copies, 61 val, 55 test |
| Hardware | 1x A100 80 GB PCIe on vast.ai, $1.07 an hour |
| Time | download 16 min, preprocessing 48 min, training 3 h 01 min, evaluation 2 h 24 min |
| Cost | about $7 for this run |
| Code | `3100b46` |
| Trainer | ltx-trainer at `c3a7efb` with `logs/ltx-2.patch` |

`env.txt` shows `ltx_face_restore_commit: 7e431b6`, which is not a commit in this repo. The code was copied to the
machine without its git history and that line read a stray folder. The commit that ran is `3100b46`, saved next to
it as `ltx-face-restore-commit.txt` on the `runs` branch of the model repo. `train_on_gpu.sh` now reads the commit from a `COMMIT` file when the code has no git history.

## Files

| File | What |
| --- | --- |
| `summary.md`, `summary.json` | Mean scores per method over the 40 test clips |
| `results.jsonl` | Scores for every clip and method |
| `shared-34-clips.json` | Mean scores on the 34 clips KEEP was also scored on |
| `config.yaml` | The resolved ltx-trainer config |
| `env.txt` | Model and dataset revisions, GPU |

The [`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the model repo holds the rest under `v0.2/`: checkpoints every 500
steps, validation videos, evaluation videos, the training log, the offline Weights & Biases run, `uv.lock` and
`pip freeze`.

To repeat it, run `scripts/train_on_gpu.sh` at `3100b46` with `DATASET_REPO=JonathanColetti/ltx-face-restore-pairs`
at revision `e3d930ea27`. Seeds: training 42, degradations 0, 1 and 2 for train, val and test, evaluation 0.
