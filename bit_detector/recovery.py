from __future__ import annotations

from pathlib import Path

import torch

from .bit_ops import PREDICTOR_QUANT_END, PREDICTOR_QUANT_START, RESIDUAL_BITS, next_bit_target, quantize_to_bits
from .model import BitRecoveryRestormer


def build_restormer_from_checkpoint(checkpoint: dict, checkpoint_path: Path) -> BitRecoveryRestormer:
    model_cfg = checkpoint.get("model", {})
    if model_cfg.get("arch") != "restormer":
        raise ValueError(
            f"checkpoint {checkpoint_path} is not a Restormer Stage 1 checkpoint; "
            "retrain Stage 1 with the Restormer backbone"
        )
    return BitRecoveryRestormer(
        inp_channels=int(model_cfg.get("inp_channels", 3)),
        out_channels=int(model_cfg.get("out_channels", 3)),
        dim=int(model_cfg["dim"]),
        num_blocks=list(model_cfg["num_blocks"]),
        num_refinement_blocks=int(model_cfg["num_refinement_blocks"]),
        heads=list(model_cfg["heads"]),
        ffn_expansion_factor=float(model_cfg["ffn_expansion_factor"]),
        bias=bool(model_cfg.get("bias", False)),
        layer_norm_type=model_cfg.get("layer_norm_type", "WithBias"),
    )


def load_bitplane_models(
    checkpoint_dir: str | Path,
    checkpoint_name: str = "best.pt",
    device: torch.device | str = "cpu",
) -> dict[int, BitRecoveryRestormer]:
    """Loads the frozen predictors of bits 6, 7, 8 from <checkpoint_dir>/bitpos_0{6,7,8}/<checkpoint_name>."""
    models: dict[int, BitRecoveryRestormer] = {}
    checkpoint_root = Path(checkpoint_dir)
    for quant in range(PREDICTOR_QUANT_START, PREDICTOR_QUANT_END):
        checkpoint_path = checkpoint_root / f"bitpos_{quant + 1:02d}" / checkpoint_name
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"missing checkpoint for q={quant}: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        saved_quant = checkpoint.get("quant", checkpoint.get("model", {}).get("quant"))
        if saved_quant is not None and int(saved_quant) != quant:
            raise ValueError(
                f"checkpoint {checkpoint_path} was trained for q={saved_quant}, "
                f"but evaluation needs q={quant}"
            )
        model = build_restormer_from_checkpoint(checkpoint, checkpoint_path)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        models[quant] = model
    return models


def residual_maps_for_bits(
    models: dict[int, BitRecoveryRestormer],
    images: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Residual map of each target plane: |1[sigmoid(predictor logits) >= 0.5] - observed bit|."""
    maps: dict[int, torch.Tensor] = {}
    for bit in RESIDUAL_BITS:
        quant = bit - 1
        if quant not in models:
            raise KeyError(f"missing recovery model for q={quant} needed by bit{bit}")
        high_input = quantize_to_bits(images, quant)
        true_bit = next_bit_target(images, quant)
        logits = models[quant](high_input)
        probs = torch.sigmoid(logits)
        pred_bit = (probs >= 0.5).float()
        maps[bit] = (pred_bit - true_bit).abs()
    return maps


def compute_detector_residual_inputs(
    models: dict[int, BitRecoveryRestormer],
    images: torch.Tensor,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Returns the 9-channel input of the local structural branch and the per-plane maps for the statistics."""
    maps = residual_maps_for_bits(models, images)
    return torch.cat([maps[bit] for bit in RESIDUAL_BITS], dim=1), maps
