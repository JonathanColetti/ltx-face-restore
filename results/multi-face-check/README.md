# Multi face check

`ltx-face-restore restore` with more than one face per shot, tested on one RTX 4060 Ti 16 GB on vast.ai, on
23 Dec 2026, with part 4 of [`scripts/run_restore_check.sh`](../../scripts/run_restore_check.sh) and the released
v0.2 LoRA. It ran twice: once at full size ([bf16](bf16)) and once with `--quantization fp8-cast` ([fp8-cast](fp8-cast)).
LTX-2 was at `c3a7efb`.

## Scored: two test clips side by side

Four unseen test clips from four channels, two per shot, each placed at 512 px in a 1280x720 frame. Each shot plays
its clips forwards then backwards (97 frames), and the two shots are joined by a hard cut. The command was run twice
on the same video: with the default settings, which restore every face, and with `--max-faces 1`, the old behaviour.
The first 49 frames of each clip were then cut back out and scored against the clean clips with `evaluate.py`.

| Same 4 clips, bf16 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Identity ↑ | Flicker ↓ |
| --- | --- | --- | --- | --- | --- |
| Degraded input | 29.75 | 0.860 | 0.236 | 0.945 | 3.68 |
| `--max-faces 1` | 27.72 | 0.836 | 0.211 | 0.941 | 3.80 |
| Every face (default) | 27.33 | 0.841 | 0.147 | 0.945 | 3.56 |

- **Both faces are found and restored.** The log shows 2 faces in each shot (4 face tracks). With `--max-faces 1`
  only one face per shot is restored, so half the clips stay degraded.
- **The gain matches the single face check.** LPIPS falls by 38% from the input, the same as in
  [restore-check](../restore-check) (0.280 to 0.174). PSNR is below the input for the same reasons given there: extra
  encodes, resizing and blending.
- **fp8-cast scores the same.** LPIPS 0.150 against 0.147 at full size (see [fp8-cast](fp8-cast)).

## Real footage

A 640x360 CC BY interview from FineVideo with three people on a sofa, restored with `--scale auto`. All three faces
were tracked through the 8 second shot and restored, with no visible seams between them. The source video is listed in
`bf16/real-source.json`. Its videos are not published, because the interview is about a personal health story.

## Speed and memory

| | Windows | bf16 | fp8-cast |
| --- | --- | --- | --- |
| Scored, every face | 12 (2 shots, 2 faces, 3 windows each) | 1,658 s | 1,167 s |
| Scored, `--max-faces 1` | 6 | 815 s | 566 s |
| Real footage, 3 faces, output 4x larger | 18 | 2,455 s | not run |
| Peak RAM (GNU time) | | 40.5 GB | 24.7 GB |
| Peak GPU memory | | 8.4 GB | 8.4 GB |

- **Time grows with the number of faces.** Two faces took twice as long as one. Each 49 frame window took about
  133 s at full size and 93 s with fp8-cast on this card.
- **fp8-cast took 30% less time and 40% less RAM** on this card, with the same scores.
- The weights stream from RAM (`--offload cpu`), so GPU memory stays at 8.4 GB either way.

The fp8-cast run tried the first FineVideo shard for real footage and found no video with two faces large enough,
so only the bf16 run, on the next shard, has real footage.

## Versions

`env.txt` shows `ltx-face-restore unknown` because the code was copied without git: it was commit `04c4314` plus
the changes committed with this folder.

## Files

- `scored-eval-summary.md`, `scored-eval-summary.json`, `scored-eval-results.jsonl`: scores from `evaluate.py`.
- `scored-meta.json`: where each test clip was placed.
- `timings.txt`, `peak-memory.txt`, `env.txt`: speed, memory and versions.
- `bf16/real-source.json`: the FineVideo video used.

Logs, GPU memory traces and the scored videos are on the
[`runs` branch](https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/tree/runs) of the model repo, under
`multi-face-check/`.
