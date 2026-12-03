#!/usr/bin/env python3
"""Protocol-1 training: the CBP-HRR detector trained on the AIGI-Holmes training set.

Wraps check/train_residual_ai_detector.py without modifying it: the --train-dataset forensynths scanner is
replaced by a scanner of <holmes-train-root>/{0_real,1_fake}; every other argument is passed through.
The frozen bit-plane predictors are the same as in Protocol-2 and Protocol-3 (not retrained on Holmes images).
Images whose short side is below --image-size cannot give a random training patch and are skipped
(the skipped paths are written to <save-dir>/<run-name>/skipped_small_images.txt).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check.train_residual_ai_detector as base_train  # noqa: E402
from bit_detector.datasets import ImageRecord  # noqa: E402
from check.common import iter_images  # noqa: E402


def parse_holmes_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--holmes-train-root", default="/root/datasets/AIGI-Holmes/dataset")
    return parser.parse_known_args()


def arg_value(argv: list[str], name: str, default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else default


def make_holmes_scanner(train_root: str, min_side: int, run_dir: Path):
    def scan_holmes_train(_unused_root) -> list[ImageRecord]:
        records, skipped = [], []
        for class_dir, label in (("0_real", 0), ("1_fake", 1)):
            for image_path in iter_images(Path(train_root) / class_dir):
                with Image.open(image_path) as image:
                    if min(image.size) < min_side:
                        skipped.append(str(image_path))
                        continue
                records.append(ImageRecord(path=str(image_path), label=label, dataset="AIGI-Holmes",
                                           subset="Holmes-SFTSet", split="train", class_dir=class_dir))
        if int(os.environ.get("RANK", "0")) == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "skipped_small_images.txt").write_text("".join(f"{path}\n" for path in skipped))
            print(f"AIGI-Holmes train: {len(records)} images kept, {len(skipped)} skipped (short side < {min_side})",
                  flush=True)
        return records

    return scan_holmes_train


def main() -> None:
    holmes, remaining = parse_holmes_args()
    run_dir = Path(arg_value(remaining, "--save-dir", "checkpoints_residual_ai_detector")) / arg_value(remaining, "--run-name", "run")
    min_side = int(arg_value(remaining, "--image-size", "128"))
    base_train.scan_forensynths_train = make_holmes_scanner(holmes.holmes_train_root, min_side, run_dir)
    sys.argv = [sys.argv[0], "--train-dataset", "forensynths", *remaining]
    base_train.main()


if __name__ == "__main__":
    main()
