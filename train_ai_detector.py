from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from bit_detector.bit_ops import next_bit_target, quantize_to_bits, validate_quant_range
from bit_detector.datasets import BitResidualDataset, scan_real_training_roots, summarize_records
from bit_detector.model import BitRecoveryRestormer


def parse_int_list(value: str, expected_len: int, name: str) -> list[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != expected_len:
        raise argparse.ArgumentTypeError(f"{name} must contain {expected_len} comma-separated integers")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must contain only integers") from exc
    if any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError(f"{name} values must be positive")
    return values


def model_num_blocks(args: argparse.Namespace) -> list[int]:
    return parse_int_list(args.num_blocks, 4, "num_blocks")


def model_heads(args: argparse.Namespace) -> list[int]:
    return parse_int_list(args.heads, 4, "heads")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train real-only bitplane-wise recovery models for AI image detection.")
    parser.add_argument(
        "--train-roots",
        nargs="+",
        default=["/root/datasets/ImageNet", "/root/datasets/LSUN", "/root/datasets/COCO"],
        help="one or more roots to scan recursively for training images",
    )
    parser.add_argument("--run-name", default="bitplane_q5_to_q8_restormer_D32_B2334_imagenet_lsun_coco_bce")
    parser.add_argument("--save-dir", default="checkpoints_ai_detector")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--early-stop-patience", type=int, default=5, help="stop a bitplane after this many validation checks without val_loss improvement; <=0 disables")
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4, help="minimum val_loss decrease required to reset early-stop patience")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--quant-start", type=int, default=5)
    parser.add_argument("--quant-end", type=int, default=8)
    parser.add_argument("--quant", type=int, default=None, help="train only this q-bit to (q+1)-bit model; default trains all q in [quant-start, quant-end)")
    parser.add_argument("--arch", default="restormer", choices=["restormer"])
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--num-blocks", default="2,3,3,4")
    parser.add_argument("--num-refinement-blocks", type=int, default=2)
    parser.add_argument("--heads", default="1,2,4,8")
    parser.add_argument("--ffn-expansion-factor", type=float, default=2.66)
    parser.add_argument("--layer-norm-type", default="WithBias", choices=["WithBias", "BiasFree"])
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True, help="use CUDA automatic mixed precision")
    parser.add_argument("--no-amp", action="store_false", dest="amp", help="disable CUDA automatic mixed precision")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm; <=0 disables clipping")
    parser.add_argument("--max-batch-loss", type=float, default=20.0, help="abort training if a batch loss exceeds this value; <=0 disables")
    parser.add_argument("--max-logit-abs-mean", type=float, default=20.0, help="abort training if mean(abs(logits)) exceeds this value; <=0 disables")
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--patches-per-image", type=int, default=1, help="random training patches per image per epoch; <=0 uses all grid patches")
    parser.add_argument("--val-patches-per-image", type=int, default=1, help="deterministic validation crops per image; <=0 uses all grid patches")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    model_num_blocks(args)
    heads = model_heads(args)
    for level, head_count in enumerate(heads):
        level_dim = args.dim * (2**level)
        if level_dim % head_count != 0:
            parser.error(f"heads[{level}]={head_count} must divide level dim {level_dim}")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_records(records, val_ratio: float, seed: int):
    if val_ratio <= 0:
        return records, []
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = int(len(indices) * val_ratio)
    val_indices = set(indices[:val_size])
    train_records = [record for idx, record in enumerate(records) if idx not in val_indices]
    val_records = [record for idx, record in enumerate(records) if idx in val_indices]
    return train_records, val_records


def make_bitplane_batch(images: torch.Tensor, quant: int) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = quantize_to_bits(images, quant)
    targets = next_bit_target(images, quant)
    return inputs, targets


def build_recovery_model(args: argparse.Namespace) -> BitRecoveryRestormer:
    return BitRecoveryRestormer(
        inp_channels=3,
        out_channels=3,
        dim=args.dim,
        num_blocks=model_num_blocks(args),
        num_refinement_blocks=args.num_refinement_blocks,
        heads=model_heads(args),
        ffn_expansion_factor=args.ffn_expansion_factor,
        bias=args.bias,
        layer_norm_type=args.layer_norm_type,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    quant: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 0.0,
    max_batch_loss: float = 0.0,
    max_logit_abs_mean: float = 0.0,
) -> float:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_count = 0

    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc=f"{'train' if train else 'val'} q={quant}", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            inputs, targets = make_bitplane_batch(images, quant)
            amp_enabled = scaler is not None and scaler.is_enabled() and device.type == "cuda"
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(inputs)
                loss = criterion(logits, targets)
            loss_value = float(loss.detach().item())
            logit_abs_mean = float(logits.detach().float().abs().mean().item())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss detected for q={quant}")
            if max_batch_loss > 0 and loss_value > max_batch_loss:
                raise FloatingPointError(
                    f"batch loss exploded for q={quant}: loss={loss_value:.6f} > {max_batch_loss:.6f}, "
                    f"logit_abs_mean={logit_abs_mean:.6f}"
                )
            if max_logit_abs_mean > 0 and logit_abs_mean > max_logit_abs_mean:
                raise FloatingPointError(
                    f"logits exploded for q={quant}: mean(abs(logits))={logit_abs_mean:.6f} > {max_logit_abs_mean:.6f}, "
                    f"loss={loss_value:.6f}"
                )
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
            batch_size = images.size(0)
            total_loss += loss_value * batch_size
            total_count += batch_size
    return total_loss / max(total_count, 1)


def save_checkpoint(path: Path, model: nn.Module, args: argparse.Namespace, quant: int, epoch: int, val_loss: float | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "quant": quant,
            "predicts_bit": quant + 1,
            "epoch": epoch,
            "val_loss": val_loss,
            "model": {
                "arch": args.arch,
                "inp_channels": 3,
                "out_channels": 3,
                "dim": args.dim,
                "num_blocks": model_num_blocks(args),
                "num_refinement_blocks": args.num_refinement_blocks,
                "heads": model_heads(args),
                "ffn_expansion_factor": args.ffn_expansion_factor,
                "layer_norm_type": args.layer_norm_type,
                "bias": args.bias,
                "quant_start": args.quant_start,
                "quant_end": args.quant_end,
                "quant": quant,
                "predicts_bit": quant + 1,
                "loss": "BCEWithLogitsLoss",
                "amp": args.amp,
                "grad_clip": args.grad_clip,
                "weight_decay": args.weight_decay,
                "max_batch_loss": args.max_batch_loss,
                "max_logit_abs_mean": args.max_logit_abs_mean,
                "early_stop_patience": args.early_stop_patience,
                "early_stop_min_delta": args.early_stop_min_delta,
                "task": "restormer_independent_bitplane_q_to_q_plus_1",
                "training_style": "independent_true_qbit_input_logits_bce",
            },
        },
        path,
    )


def train_one_quant(
    args: argparse.Namespace,
    quant: int,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    run_dir: Path,
) -> None:
    model = build_recovery_model(args).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[16], gamma=0.2)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    quant_dir = run_dir / f"bitpos_{quant + 1:02d}"
    quant_dir.mkdir(parents=True, exist_ok=True)
    with open(quant_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    best_value = float("inf")
    best_monitor_name = "val_loss" if val_loader is not None and args.val_every > 0 else "train_loss"
    early_stop_enabled = best_monitor_name == "val_loss" and args.early_stop_patience > 0
    early_stop_wait = 0
    log_path = quant_dir / "train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "quant", "predicts_bit", "lr", "train_loss", "val_loss", "monitor_name", "monitor_value"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                quant,
                optimizer,
                scaler=scaler,
                grad_clip=args.grad_clip,
                max_batch_loss=args.max_batch_loss,
                max_logit_abs_mean=args.max_logit_abs_mean,
            )
            val_loss = None
            if val_loader is not None and args.val_every > 0 and epoch % args.val_every == 0:
                val_loss = run_epoch(model, val_loader, criterion, device, quant)
            monitor_name = "val_loss" if val_loss is not None else "train_loss"
            monitor_value = val_loss if val_loss is not None else train_loss
            writer.writerow(
                {
                    "epoch": epoch,
                    "quant": quant,
                    "predicts_bit": quant + 1,
                    "lr": current_lr,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "monitor_name": monitor_name,
                    "monitor_value": monitor_value,
                }
            )
            f.flush()
            val_text = f"{val_loss:.6f}" if val_loss is not None else "skip"
            print(f"q={quant} -> bit {quant + 1}, epoch {epoch:03d}: lr={current_lr:.2e} train_loss={train_loss:.6f} val_loss={val_text}")
            save_checkpoint(quant_dir / "last.pt", model, args, quant, epoch, val_loss)
            improved = False
            if monitor_name == best_monitor_name and monitor_value <= best_value - args.early_stop_min_delta:
                best_value = monitor_value
                improved = True
                save_checkpoint(quant_dir / "best.pt", model, args, quant, epoch, val_loss)
            if early_stop_enabled and val_loss is not None:
                early_stop_wait = 0 if improved else early_stop_wait + 1
                if early_stop_wait >= args.early_stop_patience:
                    print(
                        f"early stopping q={quant} -> bit {quant + 1} at epoch {epoch:03d}: "
                        f"best_val_loss={best_value:.6f}, patience={args.early_stop_patience}, "
                        f"min_delta={args.early_stop_min_delta:g}"
                    )
                    break
            scheduler.step()


def train_original_style_bitplanes(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    run_dir: Path,
) -> None:
    for quant in range(args.quant_start, args.quant_end):
        print(f"training Restormer independent model: q={quant} -> bit {quant + 1}")
        train_one_quant(args, quant, train_loader, val_loader, device, run_dir)


def main() -> None:
    args = parse_args()
    validate_quant_range(args.quant_start, args.quant_end)
    if args.quant is not None and not (args.quant_start <= args.quant < args.quant_end):
        raise ValueError("--quant must satisfy quant_start <= quant < quant_end")
    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be in [0, 1)")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be non-negative")
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    records = scan_real_training_roots(args.train_roots)
    if not records:
        raise RuntimeError(f"no training images found under {args.train_roots}")
    print("training roots:", json.dumps(args.train_roots, indent=2, ensure_ascii=False))
    print("training records:", json.dumps(summarize_records(records), indent=2, ensure_ascii=False))

    train_records, val_records = split_records(records, args.val_ratio, args.seed)
    train_dataset = BitResidualDataset(
        train_records,
        image_size=args.image_size,
        mode="train",
        patches_per_image=args.patches_per_image if args.patches_per_image > 0 else None,
    )
    val_dataset = (
        BitResidualDataset(
            val_records,
            image_size=args.image_size,
            mode="val",
            patches_per_image=args.val_patches_per_image if args.val_patches_per_image > 0 else None,
        )
        if val_records
        else None
    )
    print("train split records:", json.dumps(summarize_records(train_records), indent=2, ensure_ascii=False))
    if val_records:
        print("val split records:", json.dumps(summarize_records(val_records), indent=2, ensure_ascii=False))
    print(f"train patches: {len(train_dataset)}")
    if len(train_dataset) == 0:
        raise RuntimeError("no training patches were generated; check image_size and training images")
    if val_dataset is not None:
        print(f"val patches: {len(val_dataset)}")
        if len(val_dataset) == 0:
            val_dataset = None
            print("val split produced no patches; validation is disabled")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs) if val_dataset is not None else None

    run_dir = Path(args.save_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.quant is not None:
        train_one_quant(args, args.quant, train_loader, val_loader, device, run_dir)
    else:
        train_original_style_bitplanes(args, train_loader, val_loader, device, run_dir)

    print(f"saved checkpoints to {run_dir}")


if __name__ == "__main__":
    main()
