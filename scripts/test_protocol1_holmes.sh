#!/usr/bin/env bash
# Protocol-1 test: evaluate a CBP-HRR checkpoint trained on AIGI-Holmes on its 10 test generators
# (<root>/<generator>/{0_real,1_fake}, 5,000 real COCO + 5,000 generated images each).
# One 128x128 center crop per image (images whose short side is below 128 are skipped), score = sigmoid(logit),
# ACC at the fixed threshold 0.5, AP per generator; mAcc/mAP over the 10 generators.
#
#   bash scripts/test_protocol1_holmes.sh
#   CHECKPOINT=/path/to/best.pt PREDICTOR_DIR=/path/to/predictors bash scripts/test_protocol1_holmes.sh
#
# Output: $OUT_DIR/{predictions.csv,subset_metrics.csv,dataset_metrics.csv,metrics.json,paper_table.csv}
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
CHECKPOINT="${CHECKPOINT:-checkpoints_ai_detector/detector/protocol1_holmes/best.pt}"
OUT_DIR="${OUT_DIR:-results/protocol1_holmes}"
HOLMES_TEST_ROOT="${HOLMES_TEST_ROOT:-/root/datasets/AIGI-Holmes/TestSet}"
PREDICTOR_DIR="${PREDICTOR_DIR:-}"   # empty: use the predictor directory recorded in the checkpoint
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
