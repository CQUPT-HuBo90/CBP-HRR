#!/usr/bin/env bash
# Protocol-3: train CBP-HRR on the GenImage SD v1.4 training set (162,000 real + 162,000 generated).
# Parameters = the paper run residual_ai_detector_sdv4_resnet50_D32_sdv4_train_hc49_e40:
#   target planes 6/7/8, 49 residual statistics (normalized), ResNet-50 from scratch, 40 epochs,
#   AdamW lr 1e-4 (constant), weight decay 1e-4, global batch 64 on 2 GPUs, random 128x128 crop, no AMP, seed 123.
#
#   bash scripts/train_protocol3_sdv14.sh
#   GPUS=0 NPROC=1 bash scripts/train_protocol3_sdv14.sh          # one GPU; the global batch stays 64
#   RESUME=checkpoints_ai_detector/detector/protocol3_sdv14/last.pt bash scripts/train_protocol3_sdv14.sh
#
# Output: $SAVE_DIR/$RUN_NAME/{best.pt,last.pt,args.json,train_log.csv,metrics.json,data_summary.json}
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
TORCHRUN="${TORCHRUN:-torchrun}"
GENIMAGE_ROOT="${GENIMAGE_ROOT:-/root/datasets/GenImage}"
PREDICTOR_DIR="${PREDICTOR_DIR:-checkpoints_ai_detector/bitplane_q4_to_q8_restormer_D32_B2334_imagenet_lsun_bce}"
SAVE_DIR="${SAVE_DIR:-checkpoints_ai_detector/detector}"
RUN_NAME="${RUN_NAME:-protocol3_sdv14}"
EPOCHS="${EPOCHS:-40}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
RESUME="${RESUME:-}"

EXTRA=()
if [ -n "$RESUME" ]; then
  EXTRA+=(--resume "$RESUME")
fi

CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" --standalone --nproc_per_node="$NPROC" \
  check/train_residual_ai_detector.py \
  --train-dataset genimage \
  --genimage-root "$GENIMAGE_ROOT" \
  --train-genimage-subset imagenet_ai_0419_sdv4 \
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
