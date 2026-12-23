# Restore command check

`ltx-face-restore restore` tested end to end on one A100 80 GB PCIe on vast.ai, on 23 Dec 2026, with
[`scripts/run_restore_check.sh`](../../scripts/run_restore_check.sh). The code was commit `de3aeeb`, copied to the
machine as an archive (so `logs-env.txt` shows a local commit id), plus the scoring fix in the next commit. LTX-2 was
at `c3a7efb`. Videos and full logs are on the [`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the model repo, under `restore-check/`.

## 1. Scored: test clips inside full frames

Four unseen test clips from four different source videos were each placed in a 1280x720 frame and played
forwards then backwards, so every shot is 97 frames and needs three overlapping 49-frame windows. Shots are joined
with hard cuts. The command had to find the cuts, track each face, crop, restore, blend and paste back. The first
49 frames of each placed clip were then cut back out and scored against the clean clips with `evaluate.py`.

| Same 4 clips | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 28.66 | 0.835 | 0.280 | 0.933 | 4.12 |
| Restore command, whole frames | 27.02 | 0.830 | 0.174 | 0.945 | 3.54 |
| The LoRA on the 512x512 clips directly (from [first-run](../first-run)) | 29.32 | 0.884 | 0.112 | 0.941 | 2.94 |

- **It works end to end.** All three cuts were found at the right frames, every shot was tracked, and the face was
  restored and pasted back. LPIPS drops by 38% from the input and identity and flicker improve.
- **It loses some quality against restoring the clips directly.** We traced where:
  - Two extra video encodes in this test: the output video, then cutting the scored clips back out. The cut out
    clips alone differ from the frames they came from by about 41 dB PSNR, worth about 1 dB of the gap.
  - The detected crop (442 to 500 px) is smaller than the 512 px scored area, so the edges of that area stay
    unrestored by design. The command only replaces a square of twice the face size.
  - Resizing into and out of the model, and blending where windows overlap.
- **The model wrapper itself matches the evaluation.** Run through the same `LTXRestorer` on two original clips, the
  LoRA scored 30.24 and 30.42 PSNR, against 30.52 and 30.66 in the evaluation.
- **A slight darkening** (1 to 3 brightness levels) comes from the LoRA itself. It is also there when restoring the
  clips directly.
- **Without the model** (a do nothing restorer in its place), cropping, pasting and encoding keep frames at 38 to 41
  dB PSNR against the input.

## 2. Real footage

The first video in a FineVideo shard with one face in 90% of its samples: 8 seconds (200 frames) of a 640x360 CC BY
YouTube video. Two shots were found and both restored.

Looking at it closely, compression blocks around the hair and the edges of the face are cleaned up and the skin is
smoother, but the face is not much sharper (Laplacian variance 111 against 115) and it is slightly darker and
warmer. The output keeps the input resolution, so on 360p video the face is restored at 512 px and then shrunk
back to about 330 px, which throws most of the new detail away.

## Credits and what is published

Every clip shown comes from a CC BY YouTube video, credited with links in the main README under
[Results](../../README.md#results). The scores above include the third test clip, from a debate compilation
(youtube.com/watch?v=GKCxRcuLm8o). Its uploader links to the full debate on another channel, so their CC BY label
may not be theirs to give. That shot was cut from the published videos, and later checks leave the clip out.

## Speed and memory

| | Frames | Windows | Time |
| --- | --- | --- | --- |
| Scored test | 388 | 12 | 761 s |
| Real footage | 200 | 6 (2 shots) | 381 s |

About 60 s per 49-frame window, after loading the model once. Peak GPU memory was 7.3 GB, because the weights stream
from system RAM (`--offload cpu`). The machine had 2 TB of RAM, so how much RAM this needs was not measured.

## Files

- `scored-eval-summary.md`, `scored-eval-results.jsonl`: scores from `evaluate.py`.
- `scored-meta.json`: where each test clip was placed.
- `timings.txt`, `peak-memory.txt`, `logs-env.txt`: speed, GPU memory and versions.
- `real-source.json`: the FineVideo video used.
