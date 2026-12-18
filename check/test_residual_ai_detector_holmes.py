#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check.test_residual_ai_detector as base_test
from check.common import scan_forensynths_cnn_testset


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
