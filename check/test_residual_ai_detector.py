#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bit_detector.bit_ops import HANDCRAFTED_FEATURE_DIM, handcrafted_feature_names, residual_handcrafted_features
from bit_detector.datasets import BitResidualDataset
from bit_detector.model import ResidualAIDetector
from bit_detector.recovery import compute_detector_residual_inputs, load_bitplane_models
from check.common import (
    build_metrics_tables,
    label_counts,
    save_json,
    scan_forensynths_cnn_testset,
    scan_genimage_val,
    write_csv,
)


# Configuration of the CBP-HRR main model. Checkpoints written by earlier versions of the training code record
# these fields; a checkpoint whose recorded value differs (an ablation variant) is rejected.
MAIN_MODEL_CONFIG = {
    "res_bits": [6, 7, 8],
    "quant_start": 5,
    "quant_end": 8,
    "residual_input_mode": "enhanced",
    "handcrafted_residual_input_mode": "enhanced",
    "handcrafted_feature_set": "residual49",
    "exclude_handcrafted_group": "none",
    "no_handcrafted": False,
    "no_image_branch": False,
    "normalize_handcrafted": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a CBP-HRR detector checkpoint.")
    parser.add_argument("--detector-checkpoint", required=True)
    parser.add_argument("--genimage-root", default="/root/datasets/GenImage")
    parser.add_argument("--forensynths-test-root", default="/root/datasets/ForenSynths/CNN_synth_testset")
    parser.add_argument("--out-dir", default="results_residual_ai_detector")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dataset", choices=["genimage", "forensynths", "all"], default="all")
    parser.add_argument(
        "--recovery-checkpoint-dir",
        default="",
        help="bit-plane predictor directory; default: the directory recorded in the detector checkpoint",
    )
    return parser.parse_args()


def checkpoint_args(checkpoint: dict[str, object]) -> argparse.Namespace:
    raw_saved_args = checkpoint.get("args", {})
    if not isinstance(raw_saved_args, dict):
        raise ValueError("checkpoint args must be a dict")
    saved_args = dict(raw_saved_args)

    mismatches = []
    for key, expected in MAIN_MODEL_CONFIG.items():
        value = saved_args.get(key, checkpoint.get(key))
        if value is None:
            continue
        if isinstance(value, tuple):
            value = list(value)
        if value != expected:
            mismatches.append(f"{key}={value!r} (main model: {expected!r})")
    if mismatches:
        raise ValueError("this code tests only the CBP-HRR main model; the checkpoint has " + ", ".join(mismatches))

    stored_names = checkpoint.get("handcrafted_feature_names", saved_args.get("handcrafted_feature_names"))
    if stored_names is not None and list(stored_names) != list(handcrafted_feature_names()):
        raise ValueError("checkpoint handcrafted feature names do not match the 49 residual statistics")
    model_state = checkpoint.get("model_state", {})
    first_layer = model_state.get("handcrafted_encoder.net.0.weight") if isinstance(model_state, dict) else None
    if first_layer is None or first_layer.ndim != 2 or int(first_layer.shape[1]) != HANDCRAFTED_FEATURE_DIM:
        raise ValueError(f"checkpoint handcrafted encoder does not take {HANDCRAFTED_FEATURE_DIM} statistics")

    saved_args["handcrafted_feature_dim"] = HANDCRAFTED_FEATURE_DIM
    return argparse.Namespace(**saved_args)


def build_detector(saved_args: argparse.Namespace, checkpoint: dict[str, object], device: torch.device) -> ResidualAIDetector:
    detector = ResidualAIDetector(
        input_channels=9,
        handcrafted_dim=saved_args.handcrafted_feature_dim,
        handcrafted_embed_dim=saved_args.handcrafted_embed_dim,
        handcrafted_hidden_dim=saved_args.handcrafted_hidden_dim,
    )
    detector.load_state_dict(checkpoint["model_state"])
    detector.to(device)
    detector.eval()
    return detector


@torch.no_grad()
def predict_records(records, detector, recovery_models, saved_args, args, device: torch.device) -> list[dict[str, object]]:
    dataset = BitResidualDataset(
        records,
        image_size=saved_args.image_size,
        mode="val",
        patches_per_image=1,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(dataset, shuffle=False, drop_last=False, **loader_kwargs)
    rows: list[dict[str, object]] = []
    for batch in tqdm(loader, desc="test"):
        images = batch["image"].to(device, non_blocking=True)
        residual_input, residual_maps = compute_detector_residual_inputs(recovery_models, images)
        hand_features = residual_handcrafted_features(residual_maps, nonblack_threshold=saved_args.nonblack_threshold)
        logits = detector(residual_input, hand_features)
        scores = torch.sigmoid(logits).detach().cpu().tolist()
        logits_list = logits.detach().cpu().tolist()
        labels = batch["label"].long().cpu().tolist()
        batch_size = len(labels)
        for index in range(batch_size):
            score = float(scores[index])
            rows.append(
                {
                    "path": batch["path"][index],
                    "label": int(labels[index]),
                    "logit": float(logits_list[index]),
                    "fake_score": score,
                    "pred": int(score >= 0.5),
                    "dataset": batch["dataset"][index],
                    "subset": batch["subset"][index],
                    "generator": batch["generator"][index],
                    "category": batch["category"][index],
                    "class_dir": batch["class_dir"][index],
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    checkpoint = torch.load(args.detector_checkpoint, map_location="cpu")
    saved_args = checkpoint_args(checkpoint)
    detector = build_detector(saved_args, checkpoint, device)
    recovery_models = load_bitplane_models(
        args.recovery_checkpoint_dir or saved_args.recovery_checkpoint_dir,
        checkpoint_name=saved_args.recovery_checkpoint_name,
        device=device,
    )

    records = []
    if args.dataset in {"genimage", "all"}:
        records.extend(scan_genimage_val(args.genimage_root))
    if args.dataset in {"forensynths", "all"}:
        records.extend(scan_forensynths_cnn_testset(args.forensynths_test_root))
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if not records:
        raise RuntimeError("no test records found")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "data_summary.json", label_counts(records))
    rows = predict_records(records, detector, recovery_models, saved_args, args, device)
    dataset_rows, subset_rows, metrics_json = build_metrics_tables(rows)

    prediction_fields = [
        "path",
        "label",
        "logit",
        "fake_score",
        "pred",
        "dataset",
        "subset",
        "generator",
        "category",
        "class_dir",
    ]
    write_csv(out_dir / "predictions.csv", rows, prediction_fields)
    write_csv(out_dir / "subset_metrics.csv", subset_rows, ["dataset", "subset", "count", "real_count", "fake_count", "acc", "ap"])
    write_csv(out_dir / "dataset_metrics.csv", dataset_rows, ["dataset", "count", "acc", "ap", "macc", "map"])
    save_json(out_dir / "metrics.json", metrics_json)
    print(metrics_json["overall"])


if __name__ == "__main__":
    main()
