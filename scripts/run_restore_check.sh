#!/usr/bin/env bash
# Check `ltx-face-restore restore` on whole videos, on one GPU machine (written for an A100 80 GB):
#
# 1. Scored: held-out test clips placed in 1280x720 frames, each played forwards then backwards so every shot
#    spans three 49-frame windows, with a cut between shots. The command has to find the faces, split, restore,
#    blend and paste back. The first 49 frames of each placed clip are cut back out and scored against the clean
#    clips with scripts/evaluate.py, for comparison with restoring the 512x512 clips directly.
# 2. Real footage: the first talking-face video in a FineVideo shard (360p CC BY YouTube video), trimmed.
#
#   DATASET_REPO=user/ltx-face-restore-pairs LORA_REPO=user/ltx-face-restore-ic-lora scripts/run_restore_check.sh
#
# Needs a Hugging Face login with access to Lightricks/LTX-2.5, the LoRA and HuggingFaceFV/finevideo.
set -euo pipefail

DATASET_REPO=${DATASET_REPO:?set DATASET_REPO} LORA_REPO=${LORA_REPO:?set LORA_REPO}
OUTPUT_REPO=${OUTPUT_REPO:-} UPLOAD_PATH=${UPLOAD_PATH:-restore-check}
LTX_COMMIT=${LTX_COMMIT:-c3a7efb18256cba2d76cc32f5b47811d7c9ad642}
CLIPS=${CLIPS:-4} REAL_SECONDS=${REAL_SECONDS:-8}
FINEVIDEO_SHARD=${FINEVIDEO_SHARD:-data/train-00000-of-01357.parquet}
LORA=ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors
WORK=${WORK:-/workspace/restore-check}
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
LTX=$WORK/LTX-2 MODELS=$WORK/models DATA=$WORK/data LOGS=$WORK/logs RESULTS=$WORK/results
mkdir -p "$WORK" "$MODELS" "$DATA" "$LOGS" "$RESULTS"
exec > >(tee -a "$LOGS/run_restore_check.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
if ! command -v hf > /dev/null; then
  uv tool install -q "huggingface_hub[hf_transfer]"
  export PATH=$HOME/.local/bin:$PATH
fi
export HF_HUB_ENABLE_HF_TRANSFER=1

upload() {
  status=$?
  [ -n "$OUTPUT_REPO" ] || return 0
  step "upload to $OUTPUT_REPO/$UPLOAD_PATH (exit status $status)"
  hf upload "$OUTPUT_REPO" "$RESULTS" "$UPLOAD_PATH" --exclude "*/models/*" --commit-message "Restore check results" \
    || true
  hf upload "$OUTPUT_REPO" "$LOGS" "$UPLOAD_PATH/logs" --commit-message "Restore check logs" || true
}
trap upload EXIT

step "LTX-2 at $LTX_COMMIT"
[ -d "$LTX" ] || git clone --quiet https://github.com/Lightricks/LTX-2.git "$LTX"
git -C "$LTX" checkout --quiet "$LTX_COMMIT"
# The optional natten extra points at an index that returned 404 and blocked resolution; drop it.
python3 - "$LTX/packages/ltx-core/pyproject.toml" << 'PY'
import re, sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
text = re.sub(r"\nnatten = \[\n.*?\n\]\n", "\n", text, flags=re.S)
text = re.sub(r'natten = \{ index = "natten" \}\n', "", text)
text = re.sub(r'\n\[\[tool\.uv\.index\]\]\nname = "natten"\n.*?explicit = true\n', "\n", text, flags=re.S)
path.write_text(text)
PY
(cd "$LTX" && uv sync --quiet && uv pip install --quiet -e "$REPO_DIR" lpips scikit-image pyarrow)
PY=$LTX/.venv/bin/python CLI=$LTX/.venv/bin/ltx-face-restore
{
  echo "ltx-2 $(git -C "$LTX" rev-parse HEAD)"
  echo "ltx-face-restore $(git -C "$REPO_DIR" rev-parse HEAD 2> /dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} | tee "$LOGS/env.txt"
(cd "$LTX" && uv pip freeze) > "$LOGS/pip-freeze.txt"

step "models, LoRA, test pairs and one FineVideo shard"
hf download Lightricks/LTX-2.5 --local-dir "$MODELS" --quiet \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
hf download "$LORA_REPO" "$LORA" --local-dir "$MODELS" --quiet
hf download "$DATASET_REPO" --repo-type dataset --include "pairs/test/*" --local-dir "$DATA" --quiet
hf download HuggingFaceFV/finevideo "$FINEVIDEO_SHARD" --repo-type dataset --local-dir "$DATA/finevideo" --quiet

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$LOGS/gpu-memory.csv" &
MONITOR_PID=$!
timed() {
  local name=$1
  shift
  local start=$SECONDS
  "$@"
  echo "$name $((SECONDS - start)) s" | tee -a "$RESULTS/timings.txt"
}

step "1. scored: test clips placed in full frames"
S=$RESULTS/scored
"$PY" "$REPO_DIR/scripts/restore_check.py" build --pairs "$DATA/pairs/test" --out "$S" --clips "$CLIPS"
"$CLI" restore "$S/degraded.mp4" "$S/crops.mp4" --show-crops
timed scored "$CLI" restore "$S/degraded.mp4" "$S/restored.mp4" --models "$MODELS" --lora "$MODELS/$LORA"
"$PY" "$REPO_DIR/scripts/restore_check.py" extract --video "$S/restored.mp4" --meta "$S/meta.json" --out "$S/outputs"
"$PY" "$REPO_DIR/scripts/restore_check.py" stack "$S/degraded.mp4" "$S/restored.mp4" "$S/side_by_side.mp4"
# lpips ships weights in the old torch.save format, which torch 2.6+ refuses to load by default
(cd "$S" && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$PY" "$REPO_DIR/scripts/evaluate.py" --pairs subset --output eval \
  --outputs restore-command=outputs)

step "2. real footage: FineVideo"
R=$RESULTS/real
"$PY" "$REPO_DIR/scripts/restore_check.py" finevideo --shard "$DATA/finevideo/$FINEVIDEO_SHARD" --out "$R" \
  --seconds "$REAL_SECONDS"
"$CLI" restore "$R/input.mp4" "$R/crops.mp4" --show-crops
timed real "$CLI" restore "$R/input.mp4" "$R/restored.mp4" --models "$MODELS" --lora "$MODELS/$LORA"
"$PY" "$REPO_DIR/scripts/restore_check.py" stack "$R/input.mp4" "$R/restored.mp4" "$R/side_by_side.mp4"

kill "$MONITOR_PID" 2> /dev/null || true
sort -n "$LOGS/gpu-memory.csv" | tail -1 | awk '{print "peak GPU memory " $1 " MiB"}' | tee "$RESULTS/peak-memory.txt"
step "done"
