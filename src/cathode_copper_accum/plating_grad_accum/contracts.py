"""Data contracts for RMS-damped micro-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class EpochFenceError(RuntimeError):
    """Raised when a staged gradient or commit carries a stale epoch or token."""


@dataclass(frozen=True)
class AccumConfig:
    """Hyperparameters for RMS-damped gradient updates and L2 norm clipping."""

    feature_dim: int = 5
    decimal_precision: int = 32
    weight_quant: Decimal = Decimal("1e-16")
    base_lr: Decimal = Decimal("0.04")
    cycle_decay: Decimal = Decimal("0.05")
    rms_beta: Decimal = Decimal("0.9")
    rms_eps: Decimal = Decimal("1e-8")
    max_grad_norm: Decimal = Decimal("5.0")


@dataclass(frozen=True)
class PeelRateWeights:
    """Linear peel-rate model parameters in exact Decimal representation."""

    bias: Decimal
    weights: tuple[Decimal, ...]

    @classmethod
    def zeros(cls, feature_dim: int = 5) -> PeelRateWeights:
        zero = Decimal("0.0000000000000000")
        return cls(bias=zero, weights=tuple(zero for _ in range(feature_dim)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bias": str(self.bias),
            "weights": [str(item) for item in self.weights],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PeelRateWeights:
        return cls(
            bias=Decimal(str(raw["bias"])),
            weights=tuple(Decimal(str(item)) for item in raw["weights"]),
        )


@dataclass(frozen=True)
class GradSnapshot:
    """Serializable checkpoint of model weights and RMS state for an epoch."""

    epoch_id: int
    fencing_token: int
    cycle_index: int
    dosing_version: str
    params: PeelRateWeights
    rms_bias_sq: Decimal
    rms_weight_sq: tuple[Decimal, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fencing_token": self.fencing_token,
            "cycle_index": self.cycle_index,
            "dosing_version": self.dosing_version,
            "params": self.params.to_dict(),
            "rms_bias_sq": str(self.rms_bias_sq),
            "rms_weight_sq": [str(item) for item in self.rms_weight_sq],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GradSnapshot:
        return cls(
            epoch_id=int(raw["epoch_id"]),
            fencing_token=int(raw["fencing_token"]),
            cycle_index=int(raw["cycle_index"]),
            dosing_version=str(raw["dosing_version"]),
            params=PeelRateWeights.from_dict(raw["params"]),
            rms_bias_sq=Decimal(str(raw["rms_bias_sq"])),
            rms_weight_sq=tuple(Decimal(str(item)) for item in raw["rms_weight_sq"]),
        )


@dataclass(frozen=True)
class GradCommitResult:
    """Summary of an applied RMS-damped parameter update step."""

    epoch_id: int
    fencing_token: int
    cycle_index: int
    active_count: int
    effective_lr: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    updated_params: PeelRateWeights
