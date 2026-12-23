#!/usr/bin/env bash
# Score KEEP (Feng et al., ECCV 2024), a video face restoration model trained on VFHQ, on the same held-out test
# clips as scripts/evaluate.py, so the LoRA trained on this repo's CC BY data can be compared with a model trained
# on VFHQ. Evaluation only: no VFHQ data is used, and KEEP's weights and outputs are not redistributed (S-Lab
# License 1.0, non-commercial). Any CUDA GPU works.
#
#   DATASET_REPO=user/ltx-face-restore-pairs OUTPUT_REPO=user/ltx-face-restore-ic-lora scripts/run_keep_baseline.sh
#
# KEEP gets the degraded 512x512 test clip as an in-the-wild video: it detects and aligns the face itself,
# restores it, pastes it back, and upsamples the background with Real-ESRGAN, as its README recommends for real
# footage. Only the scores and logs are uploaded, to OUTPUT_REPO under baselines/keep/.
set -euo pipefail

# Run outputs go to their own branch of OUTPUT_REPO, so its main branch holds only the LoRA, workflow and card.
RUNS_BRANCH=${RUNS_BRANCH:-runs}

DATASET_REPO=${DATASET_REPO:?set DATASET_REPO} OUTPUT_REPO=${OUTPUT_REPO:-}
KEEP_COMMIT=${KEEP_COMMIT:-f382730e329d5924fcaf5344b392a6036ba59a4d}
EVAL_LIMIT=${EVAL_LIMIT:-40}
WORK=${WORK:-/workspace/keep}
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
LOGS=$WORK/logs
mkdir -p "$WORK" "$LOGS"
exec > >(tee -a "$LOGS/run_keep_baseline.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
if ! command -v hf > /dev/null; then
  uv tool install -q huggingface_hub
  export PATH=$HOME/.local/bin:$PATH
fi
upload() {
  status=$?
  [ -n "$OUTPUT_REPO" ] || return 0
  step "upload to $OUTPUT_REPO (exit status $status)"
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$WORK/eval" baselines/keep --exclude "models/*" --commit-message "KEEP (VFHQ) baseline scores" || true
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$LOGS" baselines/keep/logs --commit-message "KEEP (VFHQ) baseline logs" || true
}
trap upload EXIT

step "KEEP at $KEEP_COMMIT"
[ -d "$WORK/KEEP" ] || git clone -q https://github.com/jnjaby/KEEP "$WORK/KEEP"
cd "$WORK/KEEP"
git checkout -q "$KEEP_COMMIT"
git submodule update -q --init --recursive
uv venv -q --python 3.10 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -q torch torchvision
# KEEP pins old releases; huggingface_hub 0.25 still has the cached_download that diffusers 0.11 imports.
VIRTUAL_ENV=$PWD/.venv uv pip install -q -r requirements.txt "numpy<2" opencv-python-headless
VIRTUAL_ENV=$PWD/.venv uv pip install -q --no-build-isolation -e .
VIRTUAL_ENV=$PWD/.venv uv pip freeze > "$LOGS/pip-freeze.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$LOGS/gpu.txt"
git -C "$REPO_DIR" rev-parse HEAD > "$LOGS/ltx_face_restore_commit.txt" 2>/dev/null || true

step "test clips from $DATASET_REPO"
hf download "$DATASET_REPO" --repo-type dataset --include "pairs/test/*" --local-dir "$WORK/data" --quiet
PAIRS=$WORK/data/pairs/test

step "restore $EVAL_LIMIT clips with KEEP"
mkdir -p "$WORK/raw" "$WORK/frames"
head -n "$EVAL_LIMIT" "$PAIRS/dataset.jsonl" | while read -r line; do
  ref=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["reference_video"])' "$line")
  clean=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["video"])' "$line")
  ref_stem=$(basename "$ref" .mp4) clean_stem=$(basename "$clean" .mp4)
  [ -d "$WORK/frames/$clean_stem" ] && continue
  .venv/bin/python inference_keep.py -i "$PAIRS/$ref" -o "$WORK/raw" -s 1 --bg_upsampler realesrgan \
    --save_video_fps 25 > "$LOGS/keep_$clean_stem.log" 2>&1
  mv "$WORK/raw/$ref_stem/final_results" "$WORK/frames/$clean_stem"
  echo "$clean_stem: $(find "$WORK/frames/$clean_stem" -type f | wc -l) frames"
done

step "score"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 .venv/bin/python "$REPO_DIR/scripts/evaluate.py" \
  --pairs "$PAIRS" --output "$WORK/eval" --limit "$EVAL_LIMIT" \
  --outputs "keep-vfhq=$WORK/frames" --include "$REPO_DIR/results/first-run/results.jsonl"
step "done"
