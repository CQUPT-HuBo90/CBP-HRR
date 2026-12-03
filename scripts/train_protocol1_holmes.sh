#!/usr/bin/env bash
# Protocol-1: train CBP-HRR on the AIGI-Holmes training set (<root>/{0_real,1_fake}, about 65,000 images;
# images whose short side is below 128 are skipped). Same frozen predictors as Protocol-2/3.
# Parameters = the paper run holmes_hc49_bit678_e40; identical to Protocol-2/3 except the training set and
# 12 data-loading workers per GPU:
#   target planes 6/7/8, 49 residual statistics (normalized), ResNet-50 from scratch, 40 epochs,
#   AdamW lr 1e-4 (constant), weight decay 1e-4, global batch 64 on 2 GPUs, random 128x128 crop, no AMP, seed 123.
#
#   bash scripts/train_protocol1_holmes.sh
#   GPUS=0 NPROC=1 bash scripts/train_protocol1_holmes.sh         # one GPU; the global batch stays 64
#   RESUME=checkpoints_ai_detector/detector/protocol1_holmes/last.pt bash scripts/train_protocol1_holmes.sh
#
# Output: $SAVE_DIR/$RUN_NAME/{best.pt,last.pt,args.json,train_log.csv,metrics.json,data_summary.json,
#                              skipped_small_images.txt}
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
TORCHRUN="${TORCHRUN:-torchrun}"
HOLMES_TRAIN_ROOT="${HOLMES_TRAIN_ROOT:-/root/datasets/AIGI-Holmes/dataset}"
PREDICTOR_DIR="${PREDICTOR_DIR:-checkpoints_ai_detector/bitplane_q4_to_q8_restormer_D32_B2334_imagenet_lsun_bce}"
SAVE_DIR="${SAVE_DIR:-checkpoints_ai_detector/detector}"
RUN_NAME="${RUN_NAME:-protocol1_holmes}"
EPOCHS="${EPOCHS:-40}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
RESUME="${RESUME:-}"

EXTRA=()
if [ -n "$RESUME" ]; then
  EXTRA+=(--resume "$RESUME")
fi

CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" --standalone --nproc_per_node="$NPROC" \
  check/train_residual_ai_detector_holmes.py \
  --holmes-train-root "$HOLMES_TRAIN_ROOT" \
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
  --num-workers 12 \
  --prefetch-factor 4 \
  --nonblack-threshold 0.0392156862745098 \
  --handcrafted-embed-dim 128 \
  --handcrafted-hidden-dim 64 \
  --grad-clip 1.0 \
  --no-amp \
  --seed 123 \
  --max-train-samples "$MAX_TRAIN_SAMPLES" \
  "${EXTRA[@]}" "$@"
