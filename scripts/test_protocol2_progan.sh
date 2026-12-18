#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
CHECKPOINT="${CHECKPOINT:-checkpoints_ai_detector/detector/protocol2_progan/best.pt}"
OUT_DIR="${OUT_DIR:-results/protocol2_progan}"
GENIMAGE_ROOT="${GENIMAGE_ROOT:-/root/datasets/GenImage}"
FORENSYNTHS_TEST_ROOT="${FORENSYNTHS_TEST_ROOT:-/root/datasets/ForenSynths/CNN_synth_testset}"
PREDICTOR_DIR="${PREDICTOR_DIR:-}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

EXTRA=()
if [ -n "$PREDICTOR_DIR" ]; then
  EXTRA+=(--recovery-checkpoint-dir "$PREDICTOR_DIR")
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" check/test_residual_ai_detector.py \
  --detector-checkpoint "$CHECKPOINT" \
  --dataset all \
  --genimage-root "$GENIMAGE_ROOT" \
  --forensynths-test-root "$FORENSYNTHS_TEST_ROOT" \
  --out-dir "$OUT_DIR" \
  --batch-size 64 \
  --num-workers 8 \
  --prefetch-factor 4 \
  --max-samples "$MAX_SAMPLES" \
  "${EXTRA[@]}" "$@"

"$PYTHON" check/summarize_protocol.py --protocol 2 --out-dir "$OUT_DIR"
