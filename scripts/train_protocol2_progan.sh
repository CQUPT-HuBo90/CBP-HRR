#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
TORCHRUN="${TORCHRUN:-torchrun}"
FORENSYNTHS_TRAIN_ROOT="${FORENSYNTHS_TRAIN_ROOT:-/root/datasets/ForenSynths/progan_train}"
PREDICTOR_DIR="${PREDICTOR_DIR:-checkpoints_ai_detector/bitplane_q4_to_q8_restormer_D32_B2334_imagenet_lsun_bce}"
SAVE_DIR="${SAVE_DIR:-checkpoints_ai_detector/detector}"
RUN_NAME="${RUN_NAME:-protocol2_progan}"
EPOCHS="${EPOCHS:-40}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
RESUME="${RESUME:-}"

EXTRA=()
if [ -n "$RESUME" ]; then
  EXTRA+=(--resume "$RESUME")
fi

CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" --standalone --nproc_per_node="$NPROC" \
  check/train_residual_ai_detector.py \
  --train-dataset forensynths \
  --forensynths-train-root "$FORENSYNTHS_TRAIN_ROOT" \
  --recovery-checkpoint-dir "$PREDICTOR_DIR" \
  --recovery-checkpoint-name best.pt \
  --run-name "$RUN_NAME" \
  --save-dir "$SAVE_DIR" \
  --image-size 128 \
  --batch-size 64 \
  --epochs "$EPOCHS" \
  --lr 0.0001 \
  --weight-decay 0.0001 \
  --patches-per-image 1 \
  --num-workers 4 \
  --prefetch-factor 4 \
  --nonblack-threshold 0.0392156862745098 \
  --handcrafted-embed-dim 128 \
  --handcrafted-hidden-dim 64 \
  --grad-clip 1.0 \
  --no-amp \
  --seed 123 \
  --max-train-samples "$MAX_TRAIN_SAMPLES" \
  "${EXTRA[@]}" "$@"
