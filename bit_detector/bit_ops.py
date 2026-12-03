from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


# Target bit-planes of CBP-HRR (8 = least significant bit). Plane k is predicted from the k-1 higher planes,
# so the frozen predictors are the q -> q+1 models with q = 5, 6, 7.
RESIDUAL_BITS = (6, 7, 8)
PREDICTOR_QUANT_START = 5
PREDICTOR_QUANT_END = 8

# The 49 global residual statistics: 15 per target plane, then 4 inter-plane consistency statistics.
PER_BIT_FEATURES = (
    "mean",
    "std",
    "nonblack_ratio",
    "channel_error_r",
    "channel_error_g",
    "channel_error_b",
    "coerror_rg",
    "coerror_rb",
    "coerror_gb",
    "horizontal_adjacency_ratio",
    "vertical_adjacency_ratio",
    "boundary_density",
    "largest_component_ratio",
    "fft_low_freq_energy_ratio",
    "fft_high_freq_energy_ratio",
)
CROSS_BIT_FEATURES = (
    (6, 7, "coerror_6_7"),
    (6, 8, "coerror_6_8"),
    (7, 8, "coerror_7_8"),
)
TRIPLE_BIT_FEATURE = "coerror_6_7_8"


def validate_quant_range(quant_start: int, quant_end: int) -> None:
    if not 0 < quant_start < quant_end <= 8:
        raise ValueError("expected 0 < quant_start < quant_end <= 8 for uint8 RGB images")


def to_uint8_tensor(image: torch.Tensor) -> torch.Tensor:
    return torch.round(image.clamp(0.0, 1.0) * 255.0).to(torch.uint8)


def quantize_to_bits(image: torch.Tensor, bits: int) -> torch.Tensor:
    if not 0 < bits <= 8:
        raise ValueError("bits must be in [1, 8]")
    image_uint8 = to_uint8_tensor(image)
    shift = 8 - bits
    quantized = ((image_uint8 >> shift) << shift).float() / 255.0
    return quantized


def next_bit_target(image: torch.Tensor, quant_bits: int) -> torch.Tensor:
    if not 0 < quant_bits < 8:
        raise ValueError("quant_bits must be in [1, 7]")
    image_uint8 = to_uint8_tensor(image)
    bit_index_from_lsb = 8 - quant_bits - 1
    return ((image_uint8 >> bit_index_from_lsb) & 1).float()


def handcrafted_feature_names() -> tuple[str, ...]:
    names = [f"bit{bit}_{name}" for bit in RESIDUAL_BITS for name in PER_BIT_FEATURES]
    names.extend(name for _, _, name in CROSS_BIT_FEATURES)
    names.append(TRIPLE_BIT_FEATURE)
    return tuple(names)


HANDCRAFTED_FEATURE_DIM = len(handcrafted_feature_names())


def _boundary_density(error_mask: torch.Tensor) -> torch.Tensor:
    padded = F.pad(error_mask.float(), (1, 1, 1, 1), value=0.0).bool()
    center = padded[:, 1:-1, 1:-1]
    boundary = center & (
        ~padded[:, :-2, 1:-1]
        | ~padded[:, 2:, 1:-1]
        | ~padded[:, 1:-1, :-2]
        | ~padded[:, 1:-1, 2:]
    )
    error_count = center.sum(dim=(1, 2))
    ratio = boundary.sum(dim=(1, 2)).float() / error_count.clamp_min(1).float()
    return torch.where(error_count > 0, ratio, torch.zeros_like(ratio))


def _largest_component_ratio(error_mask: torch.Tensor) -> torch.Tensor:
    masks = error_mask.detach().to(device="cpu").numpy().astype(bool, copy=False)
    structure = ndimage.generate_binary_structure(rank=2, connectivity=1)
    ratios = np.zeros(masks.shape[0], dtype=np.float32)
    for index, mask in enumerate(masks):
        total_error = int(mask.sum())
        if total_error == 0:
            continue
        labels, component_count = ndimage.label(mask, structure=structure)
        if component_count == 0:
            continue
        component_sizes = np.bincount(labels.reshape(-1))[1:]
        ratios[index] = float(component_sizes.max() / total_error)
    return torch.as_tensor(ratios, device=error_mask.device)


def _fft_energy_ratios(error_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mask = error_mask.float()
    height, width = mask.shape[-2:]
    spectrum = torch.fft.fftshift(torch.fft.fft2(mask, dim=(-2, -1)), dim=(-2, -1))
    energy = spectrum.abs().square()
    center_y, center_x = height // 2, width // 2
    energy[:, center_y, center_x] = 0.0

    yy = torch.arange(height, device=mask.device, dtype=mask.dtype).view(height, 1)
    xx = torch.arange(width, device=mask.device, dtype=mask.dtype).view(1, width)
    radius = torch.sqrt((yy - center_y).square() + (xx - center_x).square())
    normalized_radius = radius / radius.max().clamp_min(1.0)
    total_energy = energy.sum(dim=(1, 2))
    denominator = total_energy.clamp_min(torch.finfo(energy.dtype).eps)
    low_ratio = energy[:, normalized_radius <= 0.15].sum(dim=1) / denominator
    high_ratio = energy[:, normalized_radius > 0.35].sum(dim=1) / denominator
    zeros = torch.zeros_like(total_energy)
    return (
        torch.where(total_energy > 0, low_ratio, zeros),
        torch.where(total_energy > 0, high_ratio, zeros),
    )


def residual_handcrafted_features(
    residual_maps: dict[int, torch.Tensor],
    nonblack_threshold: float = 10.0 / 255.0,
) -> torch.Tensor:
    """The 49 global residual statistics of a batch: residual_maps[bit] is a [B,3,H,W] map for bits 6, 7, 8."""
    features: list[torch.Tensor] = []
    bit_error_masks: dict[int, torch.Tensor] = {}
    expected_shape: tuple[int, int, int] | None = None

    for bit in RESIDUAL_BITS:
        if bit not in residual_maps:
            raise KeyError(f"missing residual map for bit{bit}")
        residual = residual_maps[bit].float()
        if residual.ndim != 4:
            raise ValueError(f"expected residual map [B,C,H,W], got {tuple(residual.shape)}")
        if residual.shape[1] != 3:
            raise ValueError(f"expected three RGB channels, got {residual.shape[1]}")
        current_shape = (residual.shape[0], residual.shape[2], residual.shape[3])
        if expected_shape is not None and current_shape != expected_shape:
            raise ValueError(f"all residual maps must share [B,H,W], got {expected_shape} and {current_shape}")
        expected_shape = current_shape

        channel_masks = residual > nonblack_threshold
        error_mask = channel_masks.any(dim=1)
        bit_error_masks[bit] = error_mask
        channel_errors = channel_masks.float().mean(dim=(2, 3))
        horizontal_pairs = error_mask[:, :, :-1] & error_mask[:, :, 1:] if error_mask.shape[2] > 1 else None
        vertical_pairs = error_mask[:, :-1, :] & error_mask[:, 1:, :] if error_mask.shape[1] > 1 else None
        low_freq_ratio, high_freq_ratio = _fft_energy_ratios(error_mask)

        features.extend(
            [
                residual.mean(dim=(1, 2, 3)),
                residual.flatten(1).std(dim=1, unbiased=False),
                error_mask.float().mean(dim=(1, 2)),
                channel_errors[:, 0],
                channel_errors[:, 1],
                channel_errors[:, 2],
                (channel_masks[:, 0] & channel_masks[:, 1]).float().mean(dim=(1, 2)),
                (channel_masks[:, 0] & channel_masks[:, 2]).float().mean(dim=(1, 2)),
                (channel_masks[:, 1] & channel_masks[:, 2]).float().mean(dim=(1, 2)),
                horizontal_pairs.float().mean(dim=(1, 2))
                if horizontal_pairs is not None
                else torch.zeros(residual.shape[0], device=residual.device),
                vertical_pairs.float().mean(dim=(1, 2))
                if vertical_pairs is not None
                else torch.zeros(residual.shape[0], device=residual.device),
                _boundary_density(error_mask),
                _largest_component_ratio(error_mask),
                low_freq_ratio,
                high_freq_ratio,
            ]
        )

    for bit_a, bit_b, _ in CROSS_BIT_FEATURES:
        features.append((bit_error_masks[bit_a] & bit_error_masks[bit_b]).float().mean(dim=(1, 2)))
    features.append((bit_error_masks[6] & bit_error_masks[7] & bit_error_masks[8]).float().mean(dim=(1, 2)))

    feature_tensor = torch.stack(features, dim=1)
    if feature_tensor.shape[1] != HANDCRAFTED_FEATURE_DIM:
        raise RuntimeError(
            f"handcrafted feature size mismatch: expected {HANDCRAFTED_FEATURE_DIM}, got {feature_tensor.shape[1]}"
        )
    return torch.nan_to_num(feature_tensor, nan=0.0, posinf=1.0, neginf=0.0)
