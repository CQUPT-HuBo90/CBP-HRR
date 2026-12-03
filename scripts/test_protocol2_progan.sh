#!/usr/bin/env bash
# Protocol-2 test: evaluate a CBP-HRR checkpoint trained on ProGAN on the 15 test sources of the paper
# (ForenSynths CNN_synth_testset: ProGAN, CycleGAN, BigGAN, StyleGAN, StarGAN, GauGAN, Deepfake, SAN;
#  GenImage val: SD v1.4, SD v1.5, ADM, GLIDE, Midjourney, Wukong, VQDM).
# One 128x128 center crop per image (images whose short side is below 128 are skipped), score = sigmoid(logit),
# ACC at the fixed threshold 0.5, AP per source; mAcc/mAP over the 15 sources.
#
#   bash scripts/test_protocol2_progan.sh
#   CHECKPOINT=/path/to/best.pt PREDICTOR_DIR=/path/to/predictors bash scripts/test_protocol2_progan.sh
#
# Output: $OUT_DIR/{predictions.csv,subset_metrics.csv,dataset_metrics.csv,metrics.json,paper_table.csv}
# paper_table.csv holds the row of Tables II/III (x100, truncated). The test also scans 6 extra subsets
# (ForenSynths crn, imle, seeingdark, stylegan2, whichfaceisreal; GenImage biggan) that the paper does not report.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
CHECKPOINT="${CHECKPOINT:-checkpoints_ai_detector/detector/protocol2_progan/best.pt}"
OUT_DIR="${OUT_DIR:-results/protocol2_progan}"
GENIMAGE_ROOT="${GENIMAGE_ROOT:-/root/datasets/GenImage}"
FORENSYNTHS_TEST_ROOT="${FORENSYNTHS_TEST_ROOT:-/root/datasets/ForenSynths/CNN_synth_testset}"
PREDICTOR_DIR="${PREDICTOR_DIR:-}"   # empty: use the predictor directory recorded in the checkpoint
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
