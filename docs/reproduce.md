# Reproducing the dataset and the LoRA

Every number in the README comes from the commands below. Each step writes its settings, software versions and
full logs next to its output, and those logs are published with the dataset and the weights.

## 1. Build the clean clips (CPU machine)

A many-core machine with ~400 GB of disk, Python 3.11+, uv, ffmpeg and yt-dlp. The released dataset was built on
a 32-core vast.ai instance.

```bash
git clone https://github.com/JonathanColetti/ltx-face-restore.git && cd ltx-face-restore && uv sync
curl -LO https://github.com/tcwang0509/TalkingHead-1KH/raw/main/data_list.zip && unzip data_list.zip
cat data_list/train_video_ids.txt data_list/val_video_ids.txt > ids.txt

uv run python scripts/build_dataset.py ids.txt data/build \
  --section 15-195 --max-clips-per-source 5 --download-workers 6 --curate-workers 16
```

The run resumes where it stopped. Each video's outcome, download section and timings are in
`data/build/status.jsonl` (the last row per video wins), and each (re)start records its arguments and versions in
`data/build/runs/`. The released build used 5-minute sections (`15-315`) for the first part of the list and
3-minute sections after that; `stats.json` lists how many videos used each.

YouTube answers a fast downloader with a bot check. The script then pauses every download, doubling the pause up to
30 minutes, and retries the video later. Keep `--download-workers` low. Six, with the built-in sleeps, never
triggered a check.

## 2. Filter, split and build pairs

```bash
# Zero-shot CLIP realness (drops cartoons, game footage, posters, young children) and colourfulness, CPU only
uv run --no-project --with open_clip_torch --with opencv-python-headless \
    --with torch --index https://download.pytorch.org/whl/cpu python scripts/score_realness.py data/build
uv run python scripts/finalize_dataset.py data/build data/release --workers 16 --repo-id <user>/ltx-face-restore-pairs
# Dataset v2: drop the 78 clips the audit found (results/dataset-audit), keeping every other pair as it is
uv run python scripts/remove_clips.py data/release results/dataset-audit/removals.json --repo-id <user>/ltx-face-restore-pairs
```

`finalize_dataset.py --exclude results/dataset-audit/removals.json` also leaves those clips out, but it numbers
the remaining clips again, so their degradations differ from dataset v2. Use `remove_clips.py` to match v2 exactly.

Defaults of `finalize_dataset.py`. The filters are the ones in the [README Dataset table](../README.md#dataset).

| Setting | Default | Option |
| --- | --- | --- |
| CLIP probability of "a photo of a real person" | at least 0.5 | `--min-realness` |
| Colourfulness (drops black and white) | at least 5 | `--min-colourfulness` |
| Face sharpness | at least 60 | `--min-sharpness` |
| Non-rigid motion (drops slideshows) | at least 5 | `--min-motion` |
| Face crop | at least 512 px | `--min-side` |
| Clips per channel | at most 15 | `--max-clips-per-channel` |
| Channels in test and validation, by SHA-256 of the channel name | 4% and 2% | `--test-percent`, `--val-percent` |
| Degraded copies of each training clip | 2 | `--train-copies` |
| Degradation seed | 0 train, 1 val, 2 test | fixed |

Each clip's random stream is seeded by `(seed, clip index)`, so the pairs are the same for any number of workers.
`degradations.jsonl` lists the parameters drawn for every reference clip.

Upload, private by default:

```bash
hf repos create <user>/ltx-face-restore-pairs --repo-type dataset --private --exist-ok
hf upload <user>/ltx-face-restore-pairs data/release . --repo-type dataset  # huggingface_hub >= 2: large folders are split into several commits
```

## 3. Train and evaluate (one 80 GB GPU)

Needs a Hugging Face login that has accepted the
[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) terms, and a GPU driver for CUDA 13.2.

```bash
DATASET_REPO=<user>/ltx-face-restore-pairs OUTPUT_REPO=<user>/ltx-face-restore-ic-lora \
  scripts/train_on_gpu.sh
```

The script checks out `Lightricks/LTX-2` at a pinned commit, downloads the LTX-2.5 weights, fills in
[`configs/face_restore_ic_lora.yaml`](../configs/face_restore_ic_lora.yaml), preprocesses, trains (seed 42), and
evaluates checkpoints every 1500 steps on the first 40 test clips with [`scripts/evaluate.py`](../scripts/evaluate.py).
It uploads everything to the `runs` branch of `OUTPUT_REPO` (set `RUNS_BRANCH` to change it, and `UPLOAD_PATH` for
a folder), even when a step fails:

```text
face_restore_ic_lora/
├── checkpoints/step_*/       LoRA weights every 500 steps
├── samples/                  validation videos during training
├── eval/                     summary.md, results.jsonl and the restored test videos
└── training_config.yaml
logs/
├── config.yaml               the resolved config
├── env.txt                   commits, model and dataset revisions, GPU
├── ltx-trainer-uv.lock       the trainer's resolved packages, plus pip-freeze*.txt
├── ltx-2.patch               drops LTX-2's optional natten extra, whose index is offline
└── *.log                     stdout of every step
wandb/                        offline Weights & Biases run with the full loss curve
```

To release a run, copy its final checkpoint to the main branch under the LoRA file name:

```bash
uvx --from huggingface_hub python -c "
from huggingface_hub import CommitOperationCopy, HfApi
HfApi().create_commit('<user>/ltx-face-restore-ic-lora', [CommitOperationCopy(
    'face_restore_ic_lora/checkpoints/step_03000/weights.safetensors',
    'ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors', src_revision='runs')], commit_message='Release')"
```

A smoke test on any small release:

```bash
DATA=/path/to/release STEPS=20 EVAL_EVERY=20 scripts/train_on_gpu.sh
```

## 4. Baselines and the ComfyUI check (any CUDA GPU)

```bash
# KEEP, a VFHQ-trained model: scores only, uploaded to the runs branch under baselines/keep/
DATASET_REPO=<user>/ltx-face-restore-pairs OUTPUT_REPO=<user>/ltx-face-restore-ic-lora scripts/run_keep_baseline.sh

# Lightricks' ComfyUI workflow with this LoRA: 10 test clips, scored, uploaded to the runs branch under comfyui-check/
DATASET_REPO=<user>/ltx-face-restore-pairs LORA_REPO=<user>/ltx-face-restore-ic-lora \
  OUTPUT_REPO=<user>/ltx-face-restore-ic-lora LIMIT=10 SCORE=1 scripts/run_comfyui_check.sh
```

The ComfyUI check pins ComfyUI and ComfyUI-LTXVideo to the commits in
[`results/comfyui-check`](../results/comfyui-check), downloads about 80 GB of models, and needs the LTX-2.5
Hugging Face terms accepted. Some vast.ai hosts bill downloads per GB, which can cost more than the GPU time for a
run this short; check an offer's download price first.
