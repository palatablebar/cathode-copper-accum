"""Data contracts for dendrite short-circuit drift gating and tank quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class DosingFenceError(RuntimeError):
    """Raised when a drift evaluation carries a stale epoch, token, or dosing version."""


@dataclass(frozen=True)
class DriftGateConfig:
    """Thresholds for shifted exponential bank weighting and outlier quarantine."""

    decimal_precision: int = 32
    score_quant: Decimal = Decimal("1e-12")
    temperature: Decimal = Decimal("1.25")
    ema_alpha: Decimal = Decimal("0.25")
    quarantine_threshold: Decimal = Decimal("2.8")
    baseline_voltage_mv: Decimal = Decimal("290.0")
    voltage_scale_mv: Decimal = Decimal("35.0")
    baseline_density: Decimal = Decimal("310.0")
    density_scale: Decimal = Decimal("30.0")


@dataclass(frozen=True)
class BankDriftRecord:
    """Per-bank dendrite severity and quarantine status."""

    cell_bank: str
    raw_severity: Decimal
    ema_severity: Decimal
    normalized_weight: Decimal
    quarantined: bool
    active_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_bank": self.cell_bank,
            "raw_severity": str(self.raw_severity),
            "ema_severity": str(self.ema_severity),
            "normalized_weight": str(self.normalized_weight),
            "quarantined": self.quarantined,
            "active_count": self.active_count,
        }


@dataclass(frozen=True)
class DriftGateVerdict:
    """Evaluation output of the dendrite drift gate for a reduced batch."""

    epoch_id: int
    fencing_token: int
    dosing_version: str
    bank_records: tuple[BankDriftRecord, ...]
    quarantined_banks: tuple[str, ...]
    healthy_fleet_mean_severity: Decimal
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fencing_token": self.fencing_token,
            "dosing_version": self.dosing_version,
            "bank_records": [rec.to_dict() for rec in self.bank_records],
            "quarantined_banks": list(self.quarantined_banks),
            "healthy_fleet_mean_severity": str(self.healthy_fleet_mean_severity),
            "gate_passed": self.gate_passed,
        }


@dataclass(frozen=True)
class DriftSnapshot:
    """Serializable drift gate checkpoint for atomic rollback."""

    epoch_id: int
    fencing_token: int
    dosing_version: str
    bank_ema: dict[str, Decimal]
    quarantined_banks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fencing_token": self.fencing_token,
            "dosing_version": self.dosing_version,
            "bank_ema": {key: str(val) for key, val in sorted(self.bank_ema.items())},
            "quarantined_banks": list(self.quarantined_banks),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DriftSnapshot:
        return cls(
            epoch_id=int(raw["epoch_id"]),
            fencing_token=int(raw["fencing_token"]),
            dosing_version=str(raw["dosing_version"]),
            bank_ema={key: Decimal(str(val)) for key, val in raw["bank_ema"].items()},
            quarantined_banks=tuple(str(item) for item in raw["quarantined_banks"]),
        )
