#!/usr/bin/env python3
"""Print a test run's per-source ACC/AP in the column order of the paper tables, with mAcc/mAP.

Reads <out-dir>/subset_metrics.csv written by the test scripts and writes <out-dir>/paper_table.csv.
Values are x100 and truncated (not rounded) to two decimals, as in the paper. mAcc/mAP are the means over
the 10 Protocol-1 generators or over the 15 Protocol-2/3 test sources; the extra subsets that the
Protocol-2/3 test also scans (ForenSynths crn, imle, seeingdark, stylegan2, whichfaceisreal and
GenImage biggan) are not part of the paper tables and are left out here.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

GANS = [("ProGAN", "ForenSynths", "progan"), ("CycleGAN", "ForenSynths", "cyclegan"),
        ("BigGAN", "ForenSynths", "biggan"), ("StyleGAN", "ForenSynths", "stylegan"),
        ("StarGAN", "ForenSynths", "stargan"), ("GauGAN", "ForenSynths", "gaugan")]
DIFFUSION = [("SD v1.4", "GenImage", "imagenet_ai_0419_sdv4"), ("SD v1.5", "GenImage", "imagenet_ai_0424_sdv5"),
             ("ADM", "GenImage", "imagenet_ai_0508_adm"), ("GLIDE", "GenImage", "imagenet_glide"),
             ("Midjourney", "GenImage", "imagenet_midjourney"), ("Wukong", "GenImage", "imagenet_ai_0424_wukong"),
             ("VQDM", "GenImage", "imagenet_ai_0419_vqdm")]
OTHERS = [("Deepfake", "ForenSynths", "deepfake"), ("SAN", "ForenSynths", "san")]
HOLMES = ["Janus", "Janus-Pro-1B", "Janus-Pro-7B", "Show-o", "LlamaGen", "Infinity", "VAR",
          "PixArt-XL", "SD35-L", "FLUX"]
COLUMNS = {
    "1": [(name, "AIGI-Holmes", name) for name in HOLMES],
    "2": GANS + DIFFUSION + OTHERS,   # Tables II/III: trained on ProGAN
    "3": DIFFUSION + GANS + OTHERS,   # Tables IV/V: trained on SD v1.4
}


def truncate(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{math.floor(value * 10000 + 1e-6) / 100:.2f}"


def to_float(text: str) -> float:
    """AP is empty when a source has only one class (possible in --max-samples runs)."""
    return float(text) if text not in ("", "None") else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", choices=sorted(COLUMNS), required=True)
    parser.add_argument("--out-dir", required=True, help="directory holding subset_metrics.csv")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    with (out_dir / "subset_metrics.csv").open(newline="") as handle:
        rows = {(row["dataset"], row["subset"]): row for row in csv.DictReader(handle)}

    table, accs, aps, missing = [], [], [], []
    for name, dataset, subset in COLUMNS[args.protocol]:
        row = rows.get((dataset, subset))
        if row is None:
            missing.append(name)
            continue
        acc, ap = to_float(row["acc"]), to_float(row["ap"])
        accs.append(acc)
        aps.append(ap)
        table.append({"source": name, "count": row["count"], "acc": truncate(acc), "ap": truncate(ap)})
    if accs and not missing:
        table.append({"source": "mean", "count": "", "acc": truncate(sum(accs) / len(accs)),
                      "ap": truncate(sum(aps) / len(aps))})

    with (out_dir / "paper_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "count", "acc", "ap"])
        writer.writeheader()
        writer.writerows(table)

    print(f"Protocol-{args.protocol}: ACC / AP (x100, truncated)")
    for row in table:
        label = "mAcc / mAP" if row["source"] == "mean" else row["source"]
        print(f"  {label:<12s} {row['acc']:>6s} {row['ap']:>6s}")
    if missing:
        print(f"  not in this run: {', '.join(missing)} (no mean is reported)")
    print(f"written: {out_dir / 'paper_table.csv'}")


if __name__ == "__main__":
    main()
