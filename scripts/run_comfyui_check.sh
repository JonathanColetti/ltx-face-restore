#!/usr/bin/env bash
# Check that the LoRA works in ComfyUI the way the README describes: install ComfyUI and Lightricks'
# ComfyUI-LTXVideo nodes, download the models the LTX-2.5 V2V IC-LoRA workflow lists, load that workflow unchanged
# in the ComfyUI frontend, swap in this LoRA and restore the first test clips. Logs peak GPU memory, the ComfyUI
# process's peak RAM and the time per clip. With SCORE=1 it also scores the results with scripts/evaluate.py, for
# comparison with the Python route. With SHIPPED=1 it runs this repo's ready-made comfyui/ltx-2.5-face-restore.json
# instead, changing only the input video and checking that every other setting is already in the file.
#
#   DATASET_REPO=user/ltx-face-restore-pairs LORA_REPO=user/ltx-face-restore-ic-lora LIMIT=10 SCORE=1 \
#     scripts/run_comfyui_check.sh
set -euo pipefail

# Run outputs go to their own branch of OUTPUT_REPO, so its main branch holds only the LoRA, workflow and card.
RUNS_BRANCH=${RUNS_BRANCH:-runs}

DATASET_REPO=${DATASET_REPO:?set DATASET_REPO} LORA_REPO=${LORA_REPO:?set LORA_REPO}
OUTPUT_REPO=${OUTPUT_REPO:-} UPLOAD_PATH=${UPLOAD_PATH:-comfyui-check}
COMFYUI_COMMIT=${COMFYUI_COMMIT:-908b255d84823bcd8449ce149bdd1ef3706a6490} LTXVIDEO_COMMIT=${LTXVIDEO_COMMIT:-ced6bad92b82f90028e1e1fd5a37527302550fc5}
WORKFLOW=${WORKFLOW:-example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json}
LORA=ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors
LIMIT=${LIMIT:-10} SCORE=${SCORE:-0} SHIPPED=${SHIPPED:-0} COMFY_ARGS=${COMFY_ARGS:-}
WORK=${WORK:-/workspace/comfyui-check}
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
COMFY=$WORK/ComfyUI LOGS=$WORK/logs
mkdir -p "$WORK" "$LOGS"
exec > >(tee -a "$LOGS/run_comfyui_check.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
if ! command -v hf > /dev/null; then
  uv tool install -q "huggingface_hub[hf_transfer]"
  export PATH=$HOME/.local/bin:$PATH
fi
export HF_HUB_ENABLE_HF_TRANSFER=1

upload() {
  status=$?
  [ -n "${MONITOR_PID:-}" ] && kill "$MONITOR_PID" 2> /dev/null || true
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2> /dev/null || true
  [ -n "$OUTPUT_REPO" ] || return 0
  step "upload to $OUTPUT_REPO/$UPLOAD_PATH (exit status $status)"
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$WORK/results" "$UPLOAD_PATH" --exclude "models/*" --commit-message "ComfyUI check results" \
    || true
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$LOGS" "$UPLOAD_PATH/logs" --commit-message "ComfyUI check logs" || true
}
trap upload EXIT

step "ComfyUI $COMFYUI_COMMIT, ComfyUI-LTXVideo $LTXVIDEO_COMMIT"
[ -d "$COMFY" ] || git clone -q https://github.com/comfyanonymous/ComfyUI "$COMFY"
git -C "$COMFY" checkout -q "$COMFYUI_COMMIT"
NODES=$COMFY/custom_nodes/ComfyUI-LTXVideo
[ -d "$NODES" ] || git clone -q https://github.com/Lightricks/ComfyUI-LTXVideo "$NODES"
git -C "$NODES" checkout -q "$LTXVIDEO_COMMIT"
cd "$COMFY"
[ -d .venv ] || uv venv -q --python 3.12 .venv
export VIRTUAL_ENV=$COMFY/.venv
uv pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -r requirements.txt -r "$NODES/requirements.txt" playwright
.venv/bin/playwright install --with-deps chromium > "$LOGS/playwright-install.log" 2>&1
{
  echo "comfyui $(git -C "$COMFY" rev-parse HEAD)"
  echo "comfyui-ltxvideo $(git -C "$NODES" rev-parse HEAD)"
  echo "ltx-face-restore $(git -C "$REPO_DIR" rev-parse HEAD 2> /dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "host RAM $(free -g | awk '/Mem:/ {print $2}') GB (the whole machine, not this container's share)"
} | tee "$LOGS/env.txt"
uv pip freeze > "$LOGS/pip-freeze.txt"

step "models (the files the workflow's Model Links note lists)"
hf download Lightricks/LTX-2.5 --local-dir "$COMFY/models" --quiet \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
hf download Comfy-Org/gemma-4 text_encoders/gemma4_e2b_it_bf16.safetensors --local-dir "$COMFY/models" --quiet
hf download "$LORA_REPO" "$LORA" --local-dir "$COMFY/models/loras" --quiet
hf download "$DATASET_REPO" --repo-type dataset --include "pairs/test/*" --local-dir "$WORK/data" --quiet

step "start ComfyUI"
# shellcheck disable=SC2086
.venv/bin/python main.py --listen 127.0.0.1 --port 8188 $COMFY_ARGS > "$LOGS/comfyui.log" 2>&1 &
SERVER_PID=$!
until curl -sf http://127.0.0.1:8188/system_stats > /dev/null; do
  kill -0 "$SERVER_PID" || { tail -50 "$LOGS/comfyui.log"; exit 1; }
  sleep 3
done
(while true; do
  echo "$(date -u +%T),$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  sleep 2
done) > "$LOGS/memory.csv" &
MONITOR_PID=$!

step "export the workflow's API prompt from the frontend"
mkdir -p "$WORK/results"
RUN_FLAGS=() WORKFLOW_PATH=$NODES/$WORKFLOW
if [ "$SHIPPED" = 1 ]; then RUN_FLAGS=(--as-shipped) WORKFLOW_PATH=$REPO_DIR/comfyui/ltx-2.5-face-restore.json; fi
echo "workflow: $WORKFLOW_PATH"
.venv/bin/python "$REPO_DIR/scripts/comfyui_check.py" export --workflow "$WORKFLOW_PATH" --output "$WORK/results/prompt.json"

step "restore $LIMIT test clips"
.venv/bin/python "$REPO_DIR/scripts/comfyui_check.py" run --prompt "$WORK/results/prompt.json" \
  --pairs "$WORK/data/pairs/test" --comfyui "$COMFY" --output "$WORK/videos" --limit "$LIMIT" "${RUN_FLAGS[@]}"
cp "$WORK/videos/timings.jsonl" "$WORK/results/"
# free(1) shows the whole host inside a container, so RAM is the server process's own peak (VmHWM).
{
  awk -F, '{ if ($2 > g) g = $2 } END { printf "peak GPU memory %d MiB\n", g }' "$LOGS/memory.csv"
  awk '/VmHWM/ { printf "peak ComfyUI process RAM %d MiB\n", $2 / 1024 }' "/proc/$SERVER_PID/status"
} | tee "$WORK/results/peak-memory.txt"

if [ "$SCORE" = 1 ]; then
  step "score with scripts/evaluate.py"
  kill "$SERVER_PID"
  # Metric packages go into ComfyUI's venv so its CUDA torch build is kept, as in train_on_gpu.sh.
  uv pip install -q lpips scikit-image opencv-python-headless
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 .venv/bin/python "$REPO_DIR/scripts/evaluate.py" --pairs "$WORK/data/pairs/test" \
    --output "$WORK/results" --outputs "comfyui=$WORK/videos" --limit "$LIMIT"
  mkdir -p "$WORK/results/samples"
  find "$WORK/videos" -name '*.mp4' | sort | head -2 | xargs -I{} cp {} "$WORK/results/samples/"
fi
step "done"
