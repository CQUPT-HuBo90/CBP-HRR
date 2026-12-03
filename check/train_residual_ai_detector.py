#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import errno
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bit_detector.bit_ops import (
    PREDICTOR_QUANT_END,
    PREDICTOR_QUANT_START,
    RESIDUAL_BITS,
    handcrafted_feature_names,
    residual_handcrafted_features,
)
from bit_detector.datasets import BitResidualDataset
from bit_detector.model import ResidualAIDetector
from bit_detector.recovery import compute_detector_residual_inputs, load_bitplane_models
from check.common import label_counts, save_json, scan_forensynths_train, scan_genimage_train


RESUME_COMPATIBILITY_FIELDS = (
    "train_dataset",
    "genimage_root",
    "train_genimage_subset",
    "forensynths_train_root",
    "recovery_checkpoint_dir",
    "recovery_checkpoint_name",
    "image_size",
    "batch_size",
    "lr",
    "weight_decay",
    "patches_per_image",
    "nonblack_threshold",
    "handcrafted_embed_dim",
    "handcrafted_hidden_dim",
    "grad_clip",
    "amp",
    "seed",
    "max_train_samples",
    "handcrafted_feature_dim",
    "world_size",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the CBP-HRR detector (stage 2) with the frozen bit-plane predictors of stage 1."
    )
    parser.add_argument("--train-dataset", choices=["genimage", "forensynths"], default="genimage")
    parser.add_argument("--genimage-root", default="/root/datasets/GenImage")
    parser.add_argument("--train-genimage-subset", default="imagenet_ai_0419_sdv4")
    parser.add_argument("--forensynths-train-root", default="/root/datasets/ForenSynths/progan_train")
    parser.add_argument("--recovery-checkpoint-dir", required=True)
    parser.add_argument("--recovery-checkpoint-name", default="best.pt")
    parser.add_argument("--run-name", default="residual_ai_detector_sdv4_resnet50_enhanced")
    parser.add_argument("--save-dir", default="checkpoints_residual_ai_detector")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64, help="global batch size across all DDP processes")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patches-per-image", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per DDP process")
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--nonblack-threshold", type=float, default=10.0 / 255.0)
    parser.add_argument("--handcrafted-embed-dim", type=int, default=128)
    parser.add_argument("--handcrafted-hidden-dim", type=int, default=64)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=False, help="use CUDA automatic mixed precision; disabled by default for stable detector training")
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--resume", default="", help="resume from a detector checkpoint such as last.pt")
    return parser.parse_args()


def _comparable_arg(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def validate_resume_checkpoint(checkpoint: dict, args: argparse.Namespace) -> int:
    for key in ("model_state", "optimizer_state", "epoch", "args"):
        if key not in checkpoint:
            raise ValueError(f"resume checkpoint is missing {key}")

    saved_args = checkpoint["args"]
    if not isinstance(saved_args, dict):
        raise ValueError("resume checkpoint args must be a dictionary")

    mismatches: list[str] = []
    for field in RESUME_COMPATIBILITY_FIELDS:
        if field not in saved_args or not hasattr(args, field):
            continue
        saved_value = _comparable_arg(saved_args[field])
        current_value = _comparable_arg(getattr(args, field))
        if saved_value != current_value:
            mismatches.append(f"{field}: checkpoint={saved_value!r}, current={current_value!r}")
    if mismatches:
        raise ValueError("resume configuration mismatch:\n  " + "\n  ".join(mismatches))

    completed_epoch = int(checkpoint["epoch"])
    if completed_epoch < 0:
        raise ValueError(f"resume checkpoint has an invalid epoch: {completed_epoch}")
    if args.epochs < completed_epoch:
        raise ValueError(
            f"--epochs ({args.epochs}) cannot be smaller than the checkpoint epoch ({completed_epoch})"
        )

    for key in ("feature_mean", "feature_std"):
        value = checkpoint.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"resume checkpoint is missing tensor {key}")
        if value.numel() != args.handcrafted_feature_dim:
            raise ValueError(
                f"resume checkpoint {key} has {value.numel()} values; "
                f"expected {args.handcrafted_feature_dim}"
            )
    return completed_epoch


def setup_distributed() -> tuple[int, int, int, torch.device]:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


@torch.no_grad()
def collect_feature_stats(
    loader: DataLoader,
    recovery_models,
    args: argparse.Namespace,
    device: torch.device,
    is_main: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_sum = torch.zeros(args.handcrafted_feature_dim, device=device, dtype=torch.float64)
    feature_square_sum = torch.zeros_like(feature_sum)
    feature_count = torch.zeros(1, device=device, dtype=torch.float64)

    for batch in tqdm(loader, desc="feature-stats", disable=not is_main):
        images = batch["image"].to(device, non_blocking=True)
        _, residual_maps = compute_detector_residual_inputs(recovery_models, images)
        features = residual_handcrafted_features(residual_maps, nonblack_threshold=args.nonblack_threshold)
        features = features.to(dtype=torch.float64)
        feature_sum += features.sum(dim=0)
        feature_square_sum += features.square().sum(dim=0)
        feature_count += features.shape[0]

    dist.all_reduce(feature_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(feature_square_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(feature_count, op=dist.ReduceOp.SUM)
    mean = feature_sum / feature_count
    variance = (feature_square_sum / feature_count - mean.square()).clamp_min(0.0)
    std = variance.sqrt().clamp_min(1e-6)
    return mean.float().cpu(), std.float().cpu()


def run_train_epoch(
    loader: DataLoader,
    detector: DistributedDataParallel,
    recovery_models,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    args: argparse.Namespace,
    device: torch.device,
    is_main: bool,
) -> dict[str, float]:
    detector.train()
    totals = torch.zeros(3, device=device, dtype=torch.float64)

    for batch in tqdm(loader, desc="train", disable=not is_main):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].float().to(device, non_blocking=True)
        with torch.no_grad():
            residual_input, residual_maps = compute_detector_residual_inputs(recovery_models, images)
            hand_features = residual_handcrafted_features(residual_maps, nonblack_threshold=args.nonblack_threshold)

        with torch.autocast(device_type="cuda", enabled=args.amp):
            logits = detector(residual_input, hand_features)
            loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(detector.parameters(), args.grad_clip, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.numel()
        predictions = (torch.sigmoid(logits.detach()) >= 0.5).long()
        totals[0] += loss.detach().double() * batch_size
        totals[1] += batch_size
        totals[2] += (predictions == targets.long()).sum()

    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return {
        "loss": (totals[0] / totals[1]).item(),
        "acc": (totals[2] / totals[1]).item(),
        "samples": totals[1].item(),
    }


def _save_checkpoint_payload(payload: dict[str, object], path: Path) -> None:
    """Save locally first, then publish with an OSSFS-compatible fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f"{path.name}.",
        suffix=".tmp",
        dir="/tmp",
        delete=False,
    ) as handle:
        local_temporary_path = Path(handle.name)

    try:
        torch.save(payload, local_temporary_path)
        expected_size = local_temporary_path.stat().st_size
        last_replace_error: OSError | None = None

        for attempt in range(5):
            remote_temporary_path = path.with_name(
                f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
            )
            try:
                shutil.copyfile(local_temporary_path, remote_temporary_path)
                os.replace(remote_temporary_path, path)
                return
            except OSError as exc:
                transient_error_numbers = {
                    errno.EIO,
                    errno.ENOENT,
                    errno.ESTALE,
                    errno.ETIMEDOUT,
                    errno.ECONNRESET,
                }
                if not isinstance(exc, FileNotFoundError) and exc.errno not in transient_error_numbers:
                    raise
                last_replace_error = exc
                try:
                    remote_temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if attempt < 4:
                    time.sleep(min(2 ** attempt, 8))

        # Object-storage FUSE mounts can make a newly uploaded object temporarily
        # invisible to rename(). A direct copy is less atomic, but it preserves
        # training progress when all rename attempts fail.
        for attempt in range(5):
            try:
                shutil.copyfile(local_temporary_path, path)
                actual_size = path.stat().st_size
                if actual_size != expected_size:
                    raise OSError(
                        errno.EIO,
                        f"checkpoint size mismatch after OSSFS fallback: "
                        f"expected {expected_size}, got {actual_size}",
                    )
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(min(2 ** attempt, 8))
        print(
            f"warning: os.replace failed for {path}; "
            "checkpoint was published with the verified OSSFS copy fallback"
        )
    finally:
        local_temporary_path.unlink(missing_ok=True)


def save_checkpoint(
    path: Path,
    detector: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: dict[str, float],
    args: argparse.Namespace,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    scaler: torch.amp.GradScaler,
    best_epoch: int,
    best_train_loss: float,
) -> None:
    payload = {
        "model_state": detector.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "monitor_name": "train_loss",
        "monitor_value": train_metrics["loss"],
        "train_loss": train_metrics["loss"],
        "train_acc": train_metrics["acc"],
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "args": vars(args),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "handcrafted_feature_dim": args.handcrafted_feature_dim,
        "handcrafted_feature_names": args.handcrafted_feature_names,
        "res_bits": args.res_bits,
    }
    _save_checkpoint_payload(payload, path)


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0
    try:
        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed(args.seed + rank)
        if args.batch_size % world_size != 0:
            raise ValueError("--batch-size must be divisible by the number of DDP processes")

        # Fixed model configuration, recorded in args.json and in the checkpoints for the test script.
        args.res_bits = list(RESIDUAL_BITS)
        args.quant_start = PREDICTOR_QUANT_START
        args.quant_end = PREDICTOR_QUANT_END
        feature_names = handcrafted_feature_names()
        args.handcrafted_feature_dim = len(feature_names)
        args.handcrafted_feature_names = list(feature_names)
        args.world_size = world_size

        resume_checkpoint = None
        completed_epoch = 0
        if args.resume:
            resume_path = Path(args.resume).expanduser().resolve()
            if not resume_path.is_file():
                raise FileNotFoundError(f"resume checkpoint does not exist: {resume_path}")
            args.resume = str(resume_path)
            resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            completed_epoch = validate_resume_checkpoint(resume_checkpoint, args)
            if is_main:
                print(f"resuming from {resume_path} after epoch {completed_epoch}")

        if args.train_dataset == "genimage":
            records = scan_genimage_train(args.genimage_root, args.train_genimage_subset)
        else:
            records = scan_forensynths_train(args.forensynths_train_root)
        if args.max_train_samples > 0:
            records = records[: args.max_train_samples]
        if not records:
            raise RuntimeError("no training records found")

        run_dir = Path(args.save_dir) / args.run_name
        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            save_json(run_dir / "args.json", vars(args))
            save_json(run_dir / "data_summary.json", {"train": label_counts(records)})
        dist.barrier()

        train_dataset = BitResidualDataset(
            records,
            image_size=args.image_size,
            mode="train",
            patches_per_image=args.patches_per_image,
        )
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )
        loader_kwargs = {
            "batch_size": args.batch_size // world_size,
            "sampler": train_sampler,
            "num_workers": args.num_workers,
            "pin_memory": True,
            "drop_last": False,
        }
        if args.num_workers > 0:
            loader_kwargs.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})
        train_loader = DataLoader(train_dataset, **loader_kwargs)

        recovery_models = load_bitplane_models(
            args.recovery_checkpoint_dir,
            checkpoint_name=args.recovery_checkpoint_name,
            device=device,
        )
        detector = ResidualAIDetector(
            input_channels=3 * len(args.res_bits),
            handcrafted_dim=args.handcrafted_feature_dim,
            handcrafted_embed_dim=args.handcrafted_embed_dim,
            handcrafted_hidden_dim=args.handcrafted_hidden_dim,
        ).to(device)

        # The 49 statistics are standardized with the mean/std of the training set, computed once before training.
        if resume_checkpoint is not None:
            detector.load_state_dict(resume_checkpoint["model_state"])
            feature_mean = resume_checkpoint["feature_mean"].detach().float().cpu()
            feature_std = resume_checkpoint["feature_std"].detach().float().cpu()
            detector.set_handcrafted_normalization(feature_mean.to(device), feature_std.to(device))
        else:
            feature_mean, feature_std = collect_feature_stats(
                train_loader,
                recovery_models,
                args,
                device,
                is_main,
            )
            detector.set_handcrafted_normalization(feature_mean.to(device), feature_std.to(device))

        if world_size > 1:
            detector = nn.SyncBatchNorm.convert_sync_batchnorm(detector)
        detector = DistributedDataParallel(
            detector,
            device_ids=[local_rank],
            output_device=local_rank,
        )
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
        if resume_checkpoint is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
            scaler_state = resume_checkpoint.get("scaler_state")
            if scaler_state:
                scaler.load_state_dict(scaler_state)

        log_handle = None
        writer = None
        if is_main:
            log_path = run_dir / "train_log.csv"
            append_log = resume_checkpoint is not None and log_path.exists() and log_path.stat().st_size > 0
            log_handle = log_path.open("a" if append_log else "w", newline="")
            writer = csv.DictWriter(
                log_handle,
                fieldnames=["epoch", "train_loss", "train_acc", "epoch_seconds", "samples_per_second"],
            )
            if not append_log:
                writer.writeheader()

        final_metrics: dict[str, float] = (
            {
                "loss": float(resume_checkpoint["train_loss"]),
                "acc": float(resume_checkpoint["train_acc"]),
            }
            if resume_checkpoint is not None
            else {}
        )
        best_train_loss = float("inf")
        best_epoch = 0
        if resume_checkpoint is not None:
            best_train_loss = float(
                resume_checkpoint.get("best_train_loss", resume_checkpoint.get("monitor_value", float("inf")))
            )
            best_epoch = int(resume_checkpoint.get("best_epoch", completed_epoch))
            if is_main and "best_train_loss" not in resume_checkpoint:
                best_path = Path(args.resume).with_name("best.pt")
                if best_path.is_file():
                    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
                    best_train_loss = float(best_checkpoint.get("monitor_value", best_train_loss))
                    best_epoch = int(best_checkpoint.get("epoch", best_epoch))

        for epoch in range(completed_epoch + 1, args.epochs + 1):
            train_sampler.set_epoch(epoch)
            start_time = time.perf_counter()
            train_metrics = run_train_epoch(
                train_loader,
                detector,
                recovery_models,
                criterion,
                optimizer,
                scaler,
                args,
                device,
                is_main,
            )
            epoch_seconds = time.perf_counter() - start_time
            train_metrics["epoch_seconds"] = epoch_seconds
            train_metrics["samples_per_second"] = train_metrics["samples"] / epoch_seconds
            final_metrics = train_metrics

            if is_main:
                row = {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_acc": train_metrics["acc"],
                    "epoch_seconds": epoch_seconds,
                    "samples_per_second": train_metrics["samples_per_second"],
                }
                writer.writerow(row)
                log_handle.flush()
                if train_metrics["loss"] < best_train_loss:
                    best_train_loss = train_metrics["loss"]
                    best_epoch = epoch
                save_checkpoint(
                    run_dir / "last.pt",
                    detector.module,
                    optimizer,
                    epoch,
                    train_metrics,
                    args,
                    feature_mean,
                    feature_std,
                    scaler,
                    best_epoch,
                    best_train_loss,
                )
                if best_epoch == epoch:
                    save_checkpoint(
                        run_dir / "best.pt",
                        detector.module,
                        optimizer,
                        epoch,
                        train_metrics,
                        args,
                        feature_mean,
                        feature_std,
                        scaler,
                        best_epoch,
                        best_train_loss,
                    )
                print(row)
            dist.barrier()

        if is_main:
            log_handle.close()
            save_json(
                run_dir / "metrics.json",
                {
                    "epoch": args.epochs,
                    "train_loss": final_metrics["loss"],
                    "train_acc": final_metrics["acc"],
                    "best_epoch": best_epoch,
                    "best_train_loss": best_train_loss,
                },
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
