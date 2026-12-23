#!/usr/bin/env bash
# Train the face restore IC-LoRA on one 80 GB GPU from the released dataset, then upload the run.
#
#   DATASET_REPO=user/ltx-face-restore-pairs OUTPUT_REPO=user/ltx-face-restore-ic-lora scripts/train_on_gpu.sh
#
# For a smoke test, DATA=/path/to/local/release STEPS=20 with no OUTPUT_REPO skips the download and upload.
# UPLOAD_PATH puts the run in a folder of OUTPUT_REPO (default: its root). COMPARE_LORA=name=repo/file adds
# an earlier LoRA to the evaluation, scored on the same clips.
#
# Needs a Hugging Face login with access to Lightricks/LTX-2.5. Everything needed to repeat the run
# lands in $WORK/logs and is uploaded with the checkpoints: resolved config, trainer commit and
# uv.lock, package versions, model and dataset revisions, GPU info, and the full stdout of every step.
set -euo pipefail

DATASET_REPO=${DATASET_REPO:-} OUTPUT_REPO=${OUTPUT_REPO:-} UPLOAD_PATH=${UPLOAD_PATH:-.} COMPARE_LORA=${COMPARE_LORA:-}
LTX_COMMIT=${LTX_COMMIT:-c3a7efb18256cba2d76cc32f5b47811d7c9ad642}
MODEL_REPO=Lightricks/LTX-2.5
MODEL_FILES=(
  diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors
  vae/ltx-2.5-video-vae-bf16.safetensors
  vae/ltx-2.5-audio-vae-bf16.safetensors
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
)
BASELINE_REPO=Lightricks/LTX-2.5-22b-IC-LoRA-Restore
BASELINE_FILE=ltx-2.5-22b-ic-lora-restore-1.0.safetensors
export WORK=${WORK:-/workspace/run}
export MODELS=$WORK/models DATA=${DATA:-$WORK/data}
LOGS=$WORK/logs
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$MODELS" "$DATA" "$LOGS"
exec > >(tee -a "$LOGS/train_on_gpu.log") 2>&1
if ! command -v hf > /dev/null; then
  uv tool install -q "huggingface_hub[hf_transfer]"
  export PATH=$HOME/.local/bin:$PATH
fi
step() { echo "=== $(date -u +%FT%TZ) $*"; }
upload() {
  status=$?
  [ -n "$OUTPUT_REPO" ] || return 0
  step "upload to $OUTPUT_REPO (exit status $status)"
  hf repos create "$OUTPUT_REPO" --private --exist-ok
  local logs_path=logs
  [ "$UPLOAD_PATH" = . ] || logs_path=$UPLOAD_PATH/logs
  if [ -d "$WORK/outputs" ]; then
    hf upload "$OUTPUT_REPO" "$WORK/outputs" "$UPLOAD_PATH" --exclude "*state.pt" --commit-message "Training run outputs"
  fi
  hf upload "$OUTPUT_REPO" "$LOGS" "$logs_path" --commit-message "Training run logs"
}
trap upload EXIT

step "trainer at $LTX_COMMIT"
[ -d "$WORK/LTX-2" ] || git clone --quiet https://github.com/Lightricks/LTX-2.git "$WORK/LTX-2"
git -C "$WORK/LTX-2" checkout --quiet "$LTX_COMMIT"
# The optional natten extra points at an index that now returns 404 and blocks resolution; drop it.
python3 - "$WORK/LTX-2/packages/ltx-core/pyproject.toml" <<'PY'
import re, sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
text = re.sub(r"\nnatten = \[\n.*?\n\]\n", "\n", text, flags=re.S)
text = re.sub(r'natten = \{ index = "natten" \}\n', "", text)
text = re.sub(r'\n\[\[tool\.uv\.index\]\]\nname = "natten"\n.*?explicit = true\n', "\n", text, flags=re.S)
path.write_text(text)
PY
git -C "$WORK/LTX-2" diff > "$LOGS/ltx-2.patch"
(cd "$WORK/LTX-2" && uv sync --quiet)

step "models from $MODEL_REPO"
hf download "$MODEL_REPO" "${MODEL_FILES[@]}" --local-dir "$MODELS" --quiet
if [ -n "$DATASET_REPO" ]; then
  step "dataset $DATASET_REPO"
  hf download "$DATASET_REPO" --repo-type dataset --local-dir "$DATA" --quiet
fi

step "config"
mapfile -t VAL < <(head -n 4 "$DATA/pairs/val/dataset.jsonl" | python3 -c \
  'import json, sys, pathlib; [print(pathlib.Path(json.loads(l)["reference_video"]).name) for l in sys.stdin]')
export VAL_0=${VAL[0]} VAL_1=${VAL[1]:-${VAL[0]}} VAL_2=${VAL[2]:-${VAL[0]}} VAL_3=${VAL[3]:-${VAL[0]}}
python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(sys.stdin.read()))' \
  < "$REPO_DIR/configs/face_restore_ic_lora.yaml" > "$LOGS/config.yaml"
if [ -n "${STEPS:-}" ]; then sed -i "s/^  steps: .*/  steps: $STEPS/" "$LOGS/config.yaml"; fi

step "environment"
{
  echo "date: $(date -u +%FT%TZ)"
  # A copy without git history carries its commit in a COMMIT file.
  if [ -f "$REPO_DIR/COMMIT" ]; then commit=$(cat "$REPO_DIR/COMMIT")
  else commit=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown); fi
  echo "ltx_face_restore_commit: $commit"
  echo "ltx_trainer_commit: $LTX_COMMIT"
  uv run --quiet --no-project --with huggingface_hub python - "$MODEL_REPO" "$DATASET_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
api = HfApi()
print("model_revision:", api.model_info(sys.argv[1]).sha)
print("dataset_revision:", api.dataset_info(sys.argv[2]).sha if sys.argv[2] else "local")
PY
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} > "$LOGS/env.txt"
cp "$WORK/LTX-2/uv.lock" "$LOGS/ltx-trainer-uv.lock"
(cd "$WORK/LTX-2" && uv pip freeze) > "$LOGS/pip-freeze.txt"
cat "$LOGS/env.txt"

cd "$WORK/LTX-2/packages/ltx-trainer"
step "preprocess"
uv run --no-sync python scripts/preprocess.py "$LOGS/config.yaml" 2>&1 | tee "$LOGS/preprocess.log"
step "train"
WANDB_MODE=offline WANDB_DIR=$WORK/outputs uv run --no-sync python scripts/train.py "$LOGS/config.yaml" 2>&1 | tee "$LOGS/train.log"
nvidia-smi > "$LOGS/nvidia-smi-after.txt"

step "evaluate on the test split"
RUN=$WORK/outputs/face_restore_ic_lora
METHODS=()
for ckpt in "$RUN"/checkpoints/step_*; do
  n=$((10#${ckpt##*step_}))
  if (( n % ${EVAL_EVERY:-1500} == 0 )); then METHODS+=(--method "ours-step$n=$ckpt/weights.safetensors"); fi
done
if hf download "$BASELINE_REPO" "$BASELINE_FILE" --local-dir "$MODELS/baselines" --quiet; then
  METHODS+=(--method "lightricks-restore=$MODELS/baselines/$BASELINE_FILE")
else
  echo "no access to $BASELINE_REPO, skipping that baseline"
fi
if [ -n "$COMPARE_LORA" ]; then
  name=${COMPARE_LORA%%=*} spec=${COMPARE_LORA#*=}
  hf download "${spec%/*}" "${spec##*/}" --local-dir "$MODELS/compare" --quiet
  METHODS+=(--method "$name=$MODELS/compare/${spec##*/}")
fi
# Metric packages go into the trainer's venv so its CUDA torch build is kept (uv run --with would swap it).
(cd "$WORK/LTX-2" && uv pip install --quiet lpips scikit-image opencv-python-headless)
(cd "$WORK/LTX-2" && uv pip freeze) > "$LOGS/pip-freeze-eval.txt"
# lpips ships its weights as legacy (non-zip) torch files, which newer torch only loads with this flag.
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  "$WORK/LTX-2/.venv/bin/python" "$REPO_DIR/scripts/evaluate.py" \
  --pairs "$DATA/pairs/test" --models "$MODELS" --output "$RUN/eval" --seed 0 --limit "${EVAL_LIMIT:-40}" "${METHODS[@]}" \
  2>&1 | tee "$LOGS/evaluate.log"

step "done"
