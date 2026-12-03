#!/usr/bin/env python3
"""Protocol-1 test: evaluate a CBP-HRR checkpoint on the AIGI-Holmes test set (<root>/<generator>/{0_real,1_fake}).

Wraps check/test_residual_ai_detector.py without modifying it: the ForenSynths test scanner (same directory
layout) is reused, records are relabelled as dataset "AIGI-Holmes" with subset = generator, and the test
script runs with --dataset forensynths. Same preprocessing (center crop of --image-size of the checkpoint),
score (sigmoid) and threshold (0.5) as in Protocol-2 and Protocol-3. Outputs: predictions.csv,
subset_metrics.csv (per generator), dataset_metrics.csv (pooled acc/ap and mean over generators), metrics.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check.test_residual_ai_detector as base_test  # noqa: E402
from check.common import scan_forensynths_cnn_testset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--holmes-test-root", default="/root/datasets/AIGI-Holmes/TestSet")
    holmes, remaining = parser.parse_known_args()

    def scan_holmes_test(_unused_root):
        return [dataclasses.replace(record, dataset="AIGI-Holmes", subset=record.generator, split="test")
                for record in scan_forensynths_cnn_testset(holmes.holmes_test_root)]

    base_test.scan_forensynths_cnn_testset = scan_holmes_test
    sys.argv = [sys.argv[0], "--dataset", "forensynths", *remaining]
    base_test.main()


if __name__ == "__main__":
    main()
