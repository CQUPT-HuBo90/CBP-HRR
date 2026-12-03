"""CBP-HRR: cross-order bit-plane prediction and heterogeneous residual representation."""

from .bit_ops import next_bit_target, quantize_to_bits
from .model import BitRecoveryRestormer, ResidualAIDetector

__all__ = [
    "BitRecoveryRestormer",
    "ResidualAIDetector",
    "next_bit_target",
    "quantize_to_bits",
]
