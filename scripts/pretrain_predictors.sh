#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
TRAIN_ROOTS="${TRAIN_ROOTS:-/root/datasets/ImageNet /root/datasets/LSUN}"
SAVE_DIR="${SAVE_DIR:-checkpoints_ai_detector}"
RUN_NAME="${RUN_NAME:-bitplane_q4_to_q8_restormer_D32_B2334_imagenet_lsun_bce}"
QUANT="${QUANT:-}"
EPOCHS="${EPOCHS:-40}"

read -r -a ROOTS <<< "$TRAIN_ROOTS"
EXTRA=()
if [ -n "$QUANT" ]; then
  EXTRA+=(--quant "$QUANT")
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" train_ai_detector.py \
  --train-roots "${ROOTS[@]}" \
  --run-name "$RUN_NAME" \
  --save-dir "$SAVE_DIR" \
  --image-size 128 \
  --batch-size 128 \
  --epochs "$EPOCHS" \
  --val-every 2 \
  --early-stop-patience 5 \
  --early-stop-min-delta 0.0005 \
  --val-ratio 0.01 \
  --patches-per-image 1 \
  --val-patches-per-image 1 \
  --lr 0.0002 \
  --weight-decay 0.0001 \
  --quant-start 5 \
  --quant-end 8 \
  --arch restormer \
  --dim 32 \
  --num-blocks 2,3,3,4 \
  --num-refinement-blocks 2 \
  --heads 1,2,4,8 \
  --ffn-expansion-factor 2.66 \
  --layer-norm-type WithBias \
  --amp \
  --grad-clip 1.0 \
  --max-batch-loss 20.0 \
  --max-logit-abs-mean 20.0 \
  --num-workers 8 \
  --prefetch-factor 4 \
  --seed 123 \
  "${EXTRA[@]}" "$@"
