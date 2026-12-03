from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score

from bit_detector.datasets import IMAGE_EXTENSIONS, ImageRecord


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def iter_images(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if is_image_file(path))


def scan_genimage_train(root: str | Path, subset: str = "imagenet_ai_0419_sdv4") -> list[ImageRecord]:
    subset_root = Path(root) / subset / "train"
    records: list[ImageRecord] = []
    for class_dir, label in (("nature", 0), ("ai", 1)):
        image_dir = subset_root / class_dir
        for image_path in iter_images(image_dir):
            records.append(
                ImageRecord(
                    path=str(image_path),
                    label=label,
                    dataset="GenImage",
                    subset=subset,
                    split="train",
                    class_dir=class_dir,
                )
            )
    return records


def scan_forensynths_train(root: str | Path) -> list[ImageRecord]:
    root_path = Path(root)
    records: list[ImageRecord] = []
    label_dirs = {"0_real": 0, "1_fake": 1}
    for class_path in sorted(path for path in root_path.rglob("*") if path.is_dir() and path.name in label_dirs):
        relative = class_path.relative_to(root_path).parts
        if len(relative) < 2:
            continue
        generator = root_path.name.removesuffix("_train")
        category = "/".join(relative[:-1])
        class_dir = relative[-1]
        for image_path in iter_images(class_path):
            records.append(
                ImageRecord(
                    path=str(image_path),
                    label=label_dirs[class_dir],
                    dataset="ForenSynths",
                    subset=root_path.name,
                    generator=generator,
                    split="train",
                    category=category,
                    class_dir=class_dir,
                )
            )
    return records


def scan_genimage_val(root: str | Path) -> list[ImageRecord]:
    root_path = Path(root)
    records: list[ImageRecord] = []
    for subset_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
        subset = subset_dir.name
        for class_dir, label in (("nature", 0), ("ai", 1)):
            image_dir = subset_dir / "val" / class_dir
            for image_path in iter_images(image_dir):
                records.append(
                    ImageRecord(
                        path=str(image_path),
                        label=label,
                        dataset="GenImage",
                        subset=subset,
                        split="val",
                        class_dir=class_dir,
                    )
                )
    return records


def scan_forensynths_cnn_testset(root: str | Path) -> list[ImageRecord]:
    root_path = Path(root)
    records: list[ImageRecord] = []
    label_dirs = {"0_real": 0, "1_fake": 1}
    for class_path in sorted(path for path in root_path.rglob("*") if path.is_dir() and path.name in label_dirs):
        relative = class_path.relative_to(root_path).parts
        if len(relative) < 2:
            continue
        generator = relative[0]
        category = "/".join(relative[1:-1])
        class_dir = relative[-1]
        for image_path in iter_images(class_path):
            records.append(
                ImageRecord(
                    path=str(image_path),
                    label=label_dirs[class_dir],
                    dataset="ForenSynths",
                    subset="CNN_synth_testset",
                    generator=generator,
                    category=category,
                    class_dir=class_dir,
                )
            )
    return records


def label_counts(records: list[ImageRecord]) -> dict[str, int]:
    return {
        "total": len(records),
        "real": sum(record.label == 0 for record in records),
        "fake": sum(record.label == 1 for record in records),
    }


def save_json(path: str | Path, data: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(data, handle, indent=2)


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(labels: list[int], scores: list[float], threshold: float = 0.5) -> dict[str, float | int | None]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    if y_true.size == 0:
        return {"count": 0, "real_count": 0, "fake_count": 0, "acc": None, "ap": None}
    y_pred = (y_score >= threshold).astype(np.int64)
    metrics: dict[str, float | int | None] = {
        "count": int(y_true.size),
        "real_count": int((y_true == 0).sum()),
        "fake_count": int((y_true == 1).sum()),
        "acc": float(accuracy_score(y_true, y_pred)),
    }
    if len(np.unique(y_true)) < 2:
        metrics["ap"] = None
    else:
        metrics["ap"] = float(average_precision_score(y_true, y_score))
    return metrics


def subset_key(row: dict[str, object]) -> str:
    dataset = str(row["dataset"])
    if dataset == "GenImage":
        return str(row["subset"])
    if dataset == "ForenSynths":
        return str(row["generator"])
    return str(row.get("subset", ""))


def build_metrics_tables(prediction_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    dataset_groups: dict[str, list[dict[str, object]]] = {}
    subset_groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in prediction_rows:
        dataset = str(row["dataset"])
        subkey = subset_key(row)
        dataset_groups.setdefault(dataset, []).append(row)
        subset_groups.setdefault((dataset, subkey), []).append(row)

    subset_rows: list[dict[str, object]] = []
    for (dataset, subset), rows in sorted(subset_groups.items()):
        metrics = binary_metrics([int(row["label"]) for row in rows], [float(row["fake_score"]) for row in rows])
        subset_rows.append({"dataset": dataset, "subset": subset, **metrics})

    dataset_rows: list[dict[str, object]] = []
    for dataset, rows in sorted(dataset_groups.items()):
        metrics = binary_metrics([int(row["label"]) for row in rows], [float(row["fake_score"]) for row in rows])
        child_rows = [row for row in subset_rows if row["dataset"] == dataset]
        acc_values = [float(row["acc"]) for row in child_rows if row["acc"] is not None]
        ap_values = [float(row["ap"]) for row in child_rows if row["ap"] is not None]
        dataset_rows.append(
            {
                "dataset": dataset,
                "count": metrics["count"],
                "acc": metrics["acc"],
                "ap": metrics["ap"],
                "macc": float(np.mean(acc_values)) if acc_values else None,
                "map": float(np.mean(ap_values)) if ap_values else None,
            }
        )

    overall = binary_metrics(
        [int(row["label"]) for row in prediction_rows],
        [float(row["fake_score"]) for row in prediction_rows],
    )
    metrics_json = {
        "overall": overall,
        "datasets": {str(row["dataset"]): row for row in dataset_rows},
        "subsets": {f"{row['dataset']}/{row['subset']}": row for row in subset_rows},
    }
    return dataset_rows, subset_rows, metrics_json
