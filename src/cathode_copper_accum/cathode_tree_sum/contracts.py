"""Data contracts for balanced pairwise binary-tree Decimal reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class TreeSumConfig:
    """Precision and quantization rules for pairwise binary-tree reduction."""

    decimal_precision: int = 32
    leaf_quant: Decimal = Decimal("1e-18")
    feature_dim: int = 5


@dataclass(frozen=True)
class SampleGradientLeaf:
    """Exact per-sample gradient and telemetry leaf keyed canonically."""

    canonical_key: tuple[str, int, str]
    cell_bank: str
    grad_bias: Decimal
    grad_weights: tuple[Decimal, ...]
    sq_residual: Decimal
    peel_rate: Decimal
    cell_voltage_mv: Decimal
    current_density: Decimal


@dataclass(frozen=True)
class BankReductionStat:
    """Exact pairwise-reduced sufficient statistics for one electrolytic cell bank."""

    cell_bank: str
    active_count: int
    sum_sq_residual: Decimal
    sum_peel_rate: Decimal
    sum_voltage_mv: Decimal
    sum_current_density: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_bank": self.cell_bank,
            "active_count": self.active_count,
            "sum_sq_residual": str(self.sum_sq_residual),
            "sum_peel_rate": str(self.sum_peel_rate),
            "sum_voltage_mv": str(self.sum_voltage_mv),
            "sum_current_density": str(self.sum_current_density),
        }


@dataclass(frozen=True)
class ReducedBatchStats:
    """Exact reduced gradient sums and bank metrics for a slice or merged epoch."""

    active_count: int
    grad_bias_sum: Decimal
    grad_weight_sums: tuple[Decimal, ...]
    sq_residual_sum: Decimal
    bank_stats: tuple[BankReductionStat, ...]
    grad_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "grad_bias_sum": str(self.grad_bias_sum),
            "grad_weight_sums": [str(item) for item in self.grad_weight_sums],
            "sq_residual_sum": str(self.sq_residual_sum),
            "bank_stats": [stat.to_dict() for stat in self.bank_stats],
            "grad_digest": self.grad_digest,
        }


@dataclass(frozen=True)
class RetractionDelta:
    """Exact contribution delta to subtract when a late cell reading is retracted."""

    reading_key: str
    cell_bank: str
    grad_bias_delta: Decimal
    grad_weight_deltas: tuple[Decimal, ...]
    sq_residual_delta: Decimal
    peel_rate_delta: Decimal
    voltage_mv_delta: Decimal
    current_density_delta: Decimal
