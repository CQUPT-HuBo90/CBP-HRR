#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
CHECKPOINT="${CHECKPOINT:-checkpoints_ai_detector/detector/protocol1_holmes/best.pt}"
OUT_DIR="${OUT_DIR:-results/protocol1_holmes}"
HOLMES_TEST_ROOT="${HOLMES_TEST_ROOT:-/root/datasets/AIGI-Holmes/TestSet}"
PREDICTOR_DIR="${PREDICTOR_DIR:-}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

EXTRA=()
if [ -n "$PREDICTOR_DIR" ]; then
  EXTRA+=(--recovery-checkpoint-dir "$PREDICTOR_DIR")
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" check/test_residual_ai_detector_holmes.py \
  --holmes-test-root "$HOLMES_TEST_ROOT" \
  --detector-checkpoint "$CHECKPOINT" \
  --out-dir "$OUT_DIR" \
  --batch-size 64 \
  --num-workers 16 \
  --prefetch-factor 4 \
  --max-samples "$MAX_SAMPLES" \
  "${EXTRA[@]}" "$@"

"$PYTHON" check/summarize_protocol.py --protocol 1 --out-dir "$OUT_DIR"
