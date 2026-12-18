#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check.train_residual_ai_detector as base_train
from bit_detector.datasets import ImageRecord
from check.common import iter_images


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
