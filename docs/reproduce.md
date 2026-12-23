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
30 minutes, and retries the video later. Keep `--download-workers` low; 6 with the built-in sleeps never triggered a
check.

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

Defaults: CLIP probability of "a photo of a real person" >= 0.5, colourfulness >= 5 (drops black and white),
face sharpness >= 60, non-rigid motion >= 5 (drops slideshows), crop >= 512 px, at most 15 clips per
channel, 4% of channels to test and 2% to validation (by SHA-256 of the channel name), 2 degraded copies of each
training clip. Degradation seeds are 0, 1 and 2 for train, val and test, and every clip's random stream is seeded by
`(seed, clip index)`, so the pairs are identical for any number of workers. `degradations.jsonl` lists the
parameters drawn for every reference clip.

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
evaluates checkpoints every 1500 steps on the test split with [`scripts/evaluate.py`](../scripts/evaluate.py). It
uploads checkpoints, validation videos, evaluation results and `logs/` to `OUTPUT_REPO`, even when a step fails.
`logs/` holds the resolved config, `env.txt` (commits, model and dataset revisions, GPU), the trainer's resolved
`uv.lock`, `pip freeze`, the patch that drops LTX-2's optional `natten` extra, whose index is offline (`ltx-2.patch`) and the stdout of every step. The
offline Weights & Biases run under `wandb/` has the full loss curve.

A smoke test on any small release:

```bash
DATA=/path/to/release STEPS=20 EVAL_EVERY=20 scripts/train_on_gpu.sh
```

## 4. Baselines and the ComfyUI check (any CUDA GPU)

```bash
# KEEP, a VFHQ-trained model: scores only, uploaded under baselines/keep/
DATASET_REPO=<user>/ltx-face-restore-pairs OUTPUT_REPO=<user>/ltx-face-restore-ic-lora scripts/run_keep_baseline.sh

# Lightricks' ComfyUI workflow with this LoRA: 10 test clips, scored, uploaded under comfyui-check/
DATASET_REPO=<user>/ltx-face-restore-pairs LORA_REPO=<user>/ltx-face-restore-ic-lora \
  OUTPUT_REPO=<user>/ltx-face-restore-ic-lora LIMIT=10 SCORE=1 scripts/run_comfyui_check.sh
```

The ComfyUI check pins ComfyUI and ComfyUI-LTXVideo to the commits in
[`results/comfyui-check`](../results/comfyui-check), downloads about 80 GB of models, and needs the LTX-2.5
Hugging Face terms accepted. Some vast.ai hosts bill downloads per GB, which can cost more than the GPU time for a
run this short; check an offer's download price first.
