"""Data contracts for IQR-midpoint anchored cathode feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class NormConfig:
    """Precision and safety thresholds for feature normalization."""

    decimal_precision: int = 32
    scale_floor: Decimal = Decimal("1e-6")
    quant_step: Decimal = Decimal("1e-16")


@dataclass(frozen=True)
class FeatureAnchorStats:
    """Shift-anchored location and dispersion statistics for one telemetry channel."""

    feature_name: str
    q25: Decimal
    q75: Decimal
    iqr_midpoint: Decimal
    centered_mean_offset: Decimal
    scale: Decimal
    zero_variance: bool
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "q25": str(self.q25),
            "q75": str(self.q75),
            "iqr_midpoint": str(self.iqr_midpoint),
            "centered_mean_offset": str(self.centered_mean_offset),
            "scale": str(self.scale),
            "zero_variance": self.zero_variance,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FeatureAnchorStats:
        return cls(
            str(raw["feature_name"]),
            Decimal(str(raw["q25"])),
            Decimal(str(raw["q75"])),
            Decimal(str(raw["iqr_midpoint"])),
            Decimal(str(raw["centered_mean_offset"])),
            Decimal(str(raw["scale"])),
            bool(raw["zero_variance"]),
            int(raw["sample_count"]),
        )


@dataclass(frozen=True)
class BankNormProfile:
    """Normalization profile for a cell bank or global tankhouse cohort."""

    bank_id: str
    epoch_id: int
    sample_count: int
    empty_bank: bool
    feature_stats: tuple[FeatureAnchorStats, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "epoch_id": self.epoch_id,
            "sample_count": self.sample_count,
            "empty_bank": self.empty_bank,
            "feature_stats": [item.to_dict() for item in self.feature_stats],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BankNormProfile:
        return cls(
            str(raw["bank_id"]),
            int(raw["epoch_id"]),
            int(raw["sample_count"]),
            bool(raw["empty_bank"]),
            tuple(FeatureAnchorStats.from_dict(item) for item in raw["feature_stats"]),
        )


@dataclass(frozen=True)
class NormSnapshot:
    """Serializable epoch snapshot of normalization profiles across banks."""

    epoch_id: int
    fencing_token: int
    global_profile: BankNormProfile
    bank_profiles: dict[str, BankNormProfile]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fencing_token": self.fencing_token,
            "global_profile": self.global_profile.to_dict(),
            "bank_profiles": {k: v.to_dict() for k, v in sorted(self.bank_profiles.items())},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> NormSnapshot:
        return cls(
            int(raw["epoch_id"]),
            int(raw["fencing_token"]),
            BankNormProfile.from_dict(raw["global_profile"]),
            {k: BankNormProfile.from_dict(v) for k, v in raw["bank_profiles"].items()},
        )


@dataclass(frozen=True)
class NormalizedReading:
    """Exact Decimal normalized feature vector and target for one active cathode."""

    reading_id: str
    cell_bank: str
    cathode_slot: int
    harvest_ts: float
    dosing_version: str
    features: tuple[Decimal, ...]
    peel_rate: Decimal
    cell_voltage_mv: Decimal
    current_density: Decimal

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.cell_bank, self.cathode_slot, self.reading_id)
