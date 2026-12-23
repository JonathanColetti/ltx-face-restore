#!/usr/bin/env bash
# Check `ltx-face-restore restore` on whole videos, on one GPU machine (written for an A100 80 GB):
#
# 1. Scored: held-out test clips placed in 1280x720 frames, each played forwards then backwards so every shot
#    spans three 49-frame windows, with a cut between shots. The command has to find the faces, split, restore,
#    blend and paste back. The first 49 frames of each placed clip are cut back out and scored against the clean
#    clips with scripts/evaluate.py, for comparison with restoring the 512x512 clips directly.
# 2. Real footage: the first talking-face video in a FineVideo shard (360p CC BY YouTube video), trimmed, restored
#    at its own size and with --scale auto.
# 3. Upscale, scored: the placed clips shrunk to 640x360, then restored with --scale 2, restored at 360p and
#    enlarged, or only enlarged. Each is scored against the clean clips at full size.
# 4. Two faces, scored: two test clips side by side in each shot, restored with every face (the default) and with
#    --max-faces 1. Then the first FineVideo video with two faces on screen, restored with every face.
#
# SCORED=0, REAL=0, UPSCALE=0 or MULTI=0 skips a part. RESTORE_FLAGS is passed to every restore, for example
# "--quantization fp8-cast" on a GPU with less memory.
#
#   DATASET_REPO=user/ltx-face-restore-pairs LORA_REPO=user/ltx-face-restore-ic-lora scripts/run_restore_check.sh
#
# Needs a Hugging Face login with access to Lightricks/LTX-2.5, the LoRA and HuggingFaceFV/finevideo.
set -euo pipefail

# Run outputs go to their own branch of OUTPUT_REPO, so its main branch holds only the LoRA, workflow and card.
RUNS_BRANCH=${RUNS_BRANCH:-runs}

DATASET_REPO=${DATASET_REPO:?set DATASET_REPO} LORA_REPO=${LORA_REPO:?set LORA_REPO}
OUTPUT_REPO=${OUTPUT_REPO:-} UPLOAD_PATH=${UPLOAD_PATH:-restore-check}
LTX_COMMIT=${LTX_COMMIT:-c3a7efb18256cba2d76cc32f5b47811d7c9ad642}
CLIPS=${CLIPS:-4} REAL_SECONDS=${REAL_SECONDS:-8}
SCORED=${SCORED:-1} REAL=${REAL:-1} UPSCALE=${UPSCALE:-1} MULTI=${MULTI:-1}
read -r -a FLAGS <<< "${RESTORE_FLAGS:-}"
# Left out of the published test videos: a compilation of debate footage the uploader links to elsewhere, so their
# CC BY label may not be theirs to give.
EXCLUDE=${EXCLUDE:-GKCxRcuLm8o}
FINEVIDEO_SHARD=${FINEVIDEO_SHARD:-data/train-00000-of-01357.parquet}
LORA=ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors
WORK=${WORK:-/workspace/restore-check}
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
LTX=$WORK/LTX-2 MODELS=${MODELS:-$WORK/models} DATA=$WORK/data LOGS=$WORK/logs RESULTS=$WORK/results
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
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$RESULTS" "$UPLOAD_PATH" --exclude "*/models/*" --commit-message "Restore check results" \
    || true
  hf upload --revision "$RUNS_BRANCH" "$OUTPUT_REPO" "$LOGS" "$UPLOAD_PATH/logs" --commit-message "Restore check logs" || true
}
trap upload EXIT

step "LTX-2 at $LTX_COMMIT"
[ -d "$LTX" ] || git clone --quiet https://github.com/Lightricks/LTX-2.git "$LTX"
git -C "$LTX" checkout --quiet "$LTX_COMMIT"
# The optional natten extra points at an index that returns 404 and blocks resolution, so drop it.
python3 "$REPO_DIR/scripts/drop_natten.py" "$LTX/packages/ltx-core/pyproject.toml"
(cd "$LTX" && uv sync --quiet && uv pip install --quiet -e "$REPO_DIR" lpips scikit-image pyarrow)
PY=$LTX/.venv/bin/python CLI=$LTX/.venv/bin/ltx-face-restore
{
  echo "ltx-2 $(git -C "$LTX" rev-parse HEAD)"
  echo "ltx-face-restore $(git -C "$REPO_DIR" rev-parse HEAD 2> /dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "restore flags: ${RESTORE_FLAGS:-none}"
  echo "container memory limit: $(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo unknown)"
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
command -v /usr/bin/time > /dev/null || { apt-get update -qq && apt-get install -y -qq time > /dev/null; }
timed() { # also records the command's peak resident memory (GNU time %M, in KiB)
  local name=$1
  shift
  local start=$SECONDS
  /usr/bin/time -f "%M" -o "$LOGS/$name.maxrss" "$@"
  echo "$name $((SECONDS - start)) s, peak RAM $(($(tail -1 "$LOGS/$name.maxrss") / 1024)) MiB" | tee -a "$RESULTS/timings.txt"
}

CHECK=("$PY" "$REPO_DIR/scripts/restore_check.py")
score() { # folder, then name=outputs pairs
  local dir=$1
  shift
  local specs=()
  for spec in "$@"; do specs+=(--outputs "$spec"); done
  # lpips ships weights in the old torch.save format, which torch 2.6+ refuses to load by default
  (cd "$dir" && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$PY" "$REPO_DIR/scripts/evaluate.py" --pairs subset \
    --output eval "${specs[@]}")
}
width() { ffprobe -v error -select_streams v -show_entries stream=width -of csv=p=0 "$1"; }

if [ "$SCORED" = 1 ]; then
  step "1. scored: test clips placed in full frames"
  S=$RESULTS/scored
  "${CHECK[@]}" build --pairs "$DATA/pairs/test" --out "$S" --clips "$CLIPS" --exclude $EXCLUDE
  "$CLI" restore "$S/degraded.mp4" "$S/crops.mp4" --show-crops
  timed scored "$CLI" restore "$S/degraded.mp4" "$S/restored.mp4" --models "$MODELS" --lora "$MODELS/$LORA" "${FLAGS[@]}"
  "${CHECK[@]}" extract --video "$S/restored.mp4" --meta "$S/meta.json" --out "$S/outputs"
  "${CHECK[@]}" stack "$S/degraded.mp4" "$S/restored.mp4" "$S/side_by_side.mp4"
  score "$S" restore-command=outputs
fi

if [ "$REAL" = 1 ]; then
  step "2. real footage: FineVideo"
  R=$RESULTS/real
  "${CHECK[@]}" finevideo --shard "$DATA/finevideo/$FINEVIDEO_SHARD" --out "$R" --seconds "$REAL_SECONDS"
  "$CLI" restore "$R/input.mp4" "$R/crops.mp4" --show-crops
  timed real "$CLI" restore "$R/input.mp4" "$R/restored.mp4" --models "$MODELS" --lora "$MODELS/$LORA" "${FLAGS[@]}"
  "${CHECK[@]}" stack "$R/input.mp4" "$R/restored.mp4" "$R/side_by_side.mp4"
  timed real-scale-auto "$CLI" restore "$R/input.mp4" "$R/restored_scaled.mp4" --models "$MODELS" \
    --lora "$MODELS/$LORA" --scale auto "${FLAGS[@]}"
  FACTOR=$(python3 -c "print($(width "$R/restored_scaled.mp4") / $(width "$R/input.mp4"))")
  "${CHECK[@]}" enlarge "$R/input.mp4" "$FACTOR" "$R/input_enlarged.mp4"
  "${CHECK[@]}" stack "$R/input_enlarged.mp4" "$R/restored_scaled.mp4" "$R/side_by_side_scaled.mp4"
fi

if [ "$UPSCALE" = 1 ]; then
  step "3. upscale, scored: placed clips at 640x360"
  U=$RESULTS/upscale
  "${CHECK[@]}" build --pairs "$DATA/pairs/test" --out "$U" --clips "$CLIPS" --shrink 2 --exclude $EXCLUDE
  timed upscale-scale-2 "$CLI" restore "$U/degraded.mp4" "$U/restored_x2.mp4" --models "$MODELS" \
    --lora "$MODELS/$LORA" --scale 2 "${FLAGS[@]}"
  timed upscale-scale-1 "$CLI" restore "$U/degraded.mp4" "$U/restored_x1.mp4" --models "$MODELS" \
    --lora "$MODELS/$LORA" "${FLAGS[@]}"
  "${CHECK[@]}" enlarge "$U/restored_x1.mp4" 2 "$U/restored_x1_enlarged.mp4"
  "${CHECK[@]}" enlarge "$U/degraded.mp4" 2 "$U/degraded_enlarged.mp4"
  for name in restored_x2 restored_x1_enlarged degraded_enlarged; do
    "${CHECK[@]}" extract --video "$U/$name.mp4" --meta "$U/meta.json" --out "$U/outputs_$name"
  done
  "${CHECK[@]}" stack "$U/degraded_enlarged.mp4" "$U/restored_x2.mp4" "$U/side_by_side.mp4"
  score "$U" restore-scale-2=outputs_restored_x2 restore-then-enlarge=outputs_restored_x1_enlarged \
    enlarge-only=outputs_degraded_enlarged
fi

if [ "$MULTI" = 1 ]; then
  step "4. two faces, scored: two test clips side by side in each shot"
  M=$RESULTS/multi
  "${CHECK[@]}" build --pairs "$DATA/pairs/test" --out "$M" --clips "$CLIPS" --per-shot 2 --exclude $EXCLUDE
  "$CLI" restore "$M/degraded.mp4" "$M/crops.mp4" --show-crops
  timed multi-every-face "$CLI" restore "$M/degraded.mp4" "$M/restored.mp4" --models "$MODELS" \
    --lora "$MODELS/$LORA" "${FLAGS[@]}"
  timed multi-one-face "$CLI" restore "$M/degraded.mp4" "$M/restored_one.mp4" --models "$MODELS" \
    --lora "$MODELS/$LORA" --max-faces 1 "${FLAGS[@]}"
  "${CHECK[@]}" extract --video "$M/restored.mp4" --meta "$M/meta.json" --out "$M/outputs_every"
  "${CHECK[@]}" extract --video "$M/restored_one.mp4" --meta "$M/meta.json" --out "$M/outputs_one"
  "${CHECK[@]}" stack "$M/degraded.mp4" "$M/restored.mp4" "$M/side_by_side.mp4"
  score "$M" every-face=outputs_every max-faces-1=outputs_one

  step "4b. two faces, real footage: FineVideo"
  T=$RESULTS/multi-real
  # Not every shard has a video with two faces on screen, so this part may find nothing.
  if "${CHECK[@]}" finevideo --shard "$DATA/finevideo/$FINEVIDEO_SHARD" --out "$T" --seconds "$REAL_SECONDS" \
    --faces 2 --min-face 40; then
    "$CLI" restore "$T/input.mp4" "$T/crops.mp4" --show-crops
    timed multi-real "$CLI" restore "$T/input.mp4" "$T/restored.mp4" --models "$MODELS" --lora "$MODELS/$LORA" \
      --scale auto "${FLAGS[@]}"
    FACTOR=$(python3 -c "print($(width "$T/restored.mp4") / $(width "$T/input.mp4"))")
    "${CHECK[@]}" enlarge "$T/input.mp4" "$FACTOR" "$T/input_enlarged.mp4"
    "${CHECK[@]}" stack "$T/input_enlarged.mp4" "$T/restored.mp4" "$T/side_by_side.mp4"
  fi
fi

kill "$MONITOR_PID" 2> /dev/null || true
sort -n "$LOGS/gpu-memory.csv" | tail -1 | awk '{print "peak GPU memory " $1 " MiB"}' | tee "$RESULTS/peak-memory.txt"
step "done"
