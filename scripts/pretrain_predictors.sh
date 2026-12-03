#!/usr/bin/env bash
# Stage 1: train the frozen bit-plane predictors on real images only.
# Three predictors are trained, one per target plane: bit 6 (from the top 5 bits), bit 7 (top 6), bit 8 (top 7).
# Parameters = the paper run bitplane_q4_to_q8_restormer_D32_B2334_imagenet_lsun_bce:
#   ImageNet (472,428) + LSUN (360,059) = 832,487 real images, 1% held out for validation (seed 123),
#   one random 128x128 patch per image, batch 128, 40 epochs, AdamW lr 2e-4 and weight decay 1e-4,
#   lr x0.2 (to 4e-5) after epoch 16 (fixed in train_ai_detector.py), Restormer dim 32 / blocks 2,3,3,4, AMP.
# As in the paper run, one process trains bit 6, then bit 7, then bit 8 on one GPU.
#
#   bash scripts/pretrain_predictors.sh
#   QUANT=6 GPU=1 bash scripts/pretrain_predictors.sh    # only the bit-7 predictor (QUANT = target bit - 1)
#
# Output: $SAVE_DIR/$RUN_NAME/bitpos_0{6,7,8}/{best.pt,last.pt,train_log.csv}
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
