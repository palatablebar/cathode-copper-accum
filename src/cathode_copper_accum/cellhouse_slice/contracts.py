"""Data contracts for electrolytic tankhouse telemetry slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "current_density",
    "cu_conc_gl",
    "h2so4_conc_gl",
    "additive_ratio",
    "cell_voltage_mv",
)


@dataclass(frozen=True)
class CellReading:
    """Single starter-sheet cathode telemetry reading from an electrolytic cell."""

    reading_id: str
    cell_bank: str
    cathode_slot: int
    harvest_ts: float
    current_density: float
    cu_conc_gl: float
    h2so4_conc_gl: float
    additive_ratio: float
    cell_voltage_mv: float
    peel_rate: float
    is_padding: bool = False
    cell_online: bool = True
    dosing_version: str = "dose-v1.0"

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.cell_bank, self.cathode_slot, self.reading_id)

    def feature_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            self.current_density,
            self.cu_conc_gl,
            self.h2so4_conc_gl,
            self.additive_ratio,
            self.cell_voltage_mv,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reading_id": self.reading_id,
            "cell_bank": self.cell_bank,
            "cathode_slot": self.cathode_slot,
            "harvest_ts": self.harvest_ts,
            "current_density": self.current_density,
            "cu_conc_gl": self.cu_conc_gl,
            "h2so4_conc_gl": self.h2so4_conc_gl,
            "additive_ratio": self.additive_ratio,
            "cell_voltage_mv": self.cell_voltage_mv,
            "peel_rate": self.peel_rate,
            "is_padding": self.is_padding,
            "cell_online": self.cell_online,
            "dosing_version": self.dosing_version,
        }


@dataclass(frozen=True)
class FilterRejection:
    """Audit record for a filtered or rejected cathode reading."""

    reading_id: str
    cell_bank: str
    cathode_slot: int
    reason: str


@dataclass(frozen=True)
class SliceConfig:
    """Configuration governing causal windowing, sentinel filtering, and sharding."""

    cutoff_ts: float | None = None
    sentinel_values: tuple[float, ...] = (-9999.0, -999.0, 999999.0)
    shard_count: int = 3
    deduplicate_keys: bool = True


@dataclass(frozen=True)
class SlicedBatch:
    """Canonically sorted, masked, and causally filtered tankhouse batch."""

    batch_key: str
    active_readings: tuple[CellReading, ...]
    rejections: tuple[FilterRejection, ...]
    cutoff_ts: float | None
    payload_hash: str
    total_input_count: int

    @property
    def active_count(self) -> int:
        return len(self.active_readings)

    @property
    def rejected_count(self) -> int:
        return len(self.rejections)


@dataclass(frozen=True)
class ShardPartition:
    """Deterministic shard slice of active cathode readings."""

    shard_id: int
    shard_count: int
    readings: tuple[CellReading, ...] = field(default_factory=tuple)

    @property
    def count(self) -> int:
        return len(self.readings)
