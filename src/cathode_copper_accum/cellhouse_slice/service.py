"""Service layer for electrolytic tankhouse telemetry intake and slicing."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    CellReading,
    FilterRejection,
    ShardPartition,
    SliceConfig,
    SlicedBatch,
)


def canonical_reading_key(reading: CellReading) -> tuple[str, int, str]:
    """Return canonical ordering key (cell_bank, cathode_slot, reading_id)."""
    return (reading.cell_bank, int(reading.cathode_slot), reading.reading_id)


def parse_cell_reading(raw: Mapping[str, object]) -> CellReading:
    """Parse a raw telemetry dictionary into a typed CellReading."""
    return CellReading(
        reading_id=str(raw["reading_id"]),
        cell_bank=str(raw["cell_bank"]),
        cathode_slot=int(raw["cathode_slot"]),
        harvest_ts=float(raw["harvest_ts"]),
        current_density=float(raw["current_density"]),
        cu_conc_gl=float(raw["cu_conc_gl"]),
        h2so4_conc_gl=float(raw["h2so4_conc_gl"]),
        additive_ratio=float(raw["additive_ratio"]),
        cell_voltage_mv=float(raw["cell_voltage_mv"]),
        peel_rate=float(raw["peel_rate"]),
        is_padding=bool(raw.get("is_padding", False)),
        cell_online=bool(raw.get("cell_online", True)),
        dosing_version=str(raw.get("dosing_version", "dose-v1.0")),
    )


def compute_batch_payload_hash(
    readings: Sequence[CellReading],
    cutoff_ts: float | None = None,
) -> str:
    """Compute a permutation-invariant SHA-256 digest for active batch readings."""
    ordered = sorted(readings, key=canonical_reading_key)
    canonical_rows = [
        [
            item.cell_bank,
            item.cathode_slot,
            item.reading_id,
            f"{item.harvest_ts:.6f}",
            f"{item.current_density:.12g}",
            f"{item.cu_conc_gl:.12g}",
            f"{item.h2so4_conc_gl:.12g}",
            f"{item.additive_ratio:.12g}",
            f"{item.cell_voltage_mv:.12g}",
            f"{item.peel_rate:.12g}",
            item.dosing_version,
        ]
        for item in ordered
    ]
    envelope = {
        "cutoff_ts": None if cutoff_ts is None else f"{cutoff_ts:.6f}",
        "rows": canonical_rows,
    }
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CellhouseSliceService:
    """Filters, causally windows, and deterministically partitions cellhouse readings."""

    def __init__(self, config: SliceConfig | None = None) -> None:
        self._config = config or SliceConfig()

    @property
    def config(self) -> SliceConfig:
        return self._config

    def _check_rejection_reason(
        self,
        reading: CellReading,
        cutoff_ts: float | None,
    ) -> str | None:
        if reading.is_padding:
            return "padding_mask"
        if not reading.cell_online:
            return "cell_offline"
        if not math.isfinite(reading.harvest_ts):
            return "non_finite_timestamp"
        if cutoff_ts is not None and reading.harvest_ts > cutoff_ts:
            return "future_harvest_cutoff"
        if reading.cathode_slot < 0:
            return "invalid_cathode_slot"
        numeric_fields = (
            reading.current_density,
            reading.cu_conc_gl,
            reading.h2so4_conc_gl,
            reading.additive_ratio,
            reading.cell_voltage_mv,
            reading.peel_rate,
        )
        for value in numeric_fields:
            if not math.isfinite(value):
                return "non_finite_metric"
            for sentinel in self._config.sentinel_values:
                if value == sentinel:
                    return "sentinel_metric"
        return None

    def ingest_batch(
        self,
        batch_key: str,
        readings: Iterable[CellReading | Mapping[str, object]],
        cutoff_ts: float | None = None,
    ) -> SlicedBatch:
        """Apply mask, sentinel, and causal cutoff filtering with canonical sort."""
        effective_cutoff = self._config.cutoff_ts if cutoff_ts is None else cutoff_ts
        active: list[CellReading] = []
        rejections: list[FilterRejection] = []
        seen_keys: set[tuple[str, int, str]] = set()
        total_count = 0

        for item in readings:
            total_count += 1
            reading = item if isinstance(item, CellReading) else parse_cell_reading(item)
            reason = self._check_rejection_reason(reading, effective_cutoff)
            if reason is not None:
                rejections.append(
                    FilterRejection(
                        reading_id=reading.reading_id,
                        cell_bank=reading.cell_bank,
                        cathode_slot=reading.cathode_slot,
                        reason=reason,
                    )
                )
                continue

            key = canonical_reading_key(reading)
            if self._config.deduplicate_keys and key in seen_keys:
                rejections.append(
                    FilterRejection(
                        reading_id=reading.reading_id,
                        cell_bank=reading.cell_bank,
                        cathode_slot=reading.cathode_slot,
                        reason="duplicate_reading_key",
                    )
                )
                continue
            seen_keys.add(key)
            active.append(reading)

        active.sort(key=canonical_reading_key)
        rejections.sort(key=lambda r: (r.cell_bank, r.cathode_slot, r.reading_id, r.reason))
        payload_hash = compute_batch_payload_hash(active, effective_cutoff)
        return SlicedBatch(
            batch_key=batch_key,
            active_readings=tuple(active),
            rejections=tuple(rejections),
            cutoff_ts=effective_cutoff,
            payload_hash=payload_hash,
            total_input_count=total_count,
        )

    def slice_micro_batches(
        self,
        readings: Sequence[CellReading],
        batch_size: int,
    ) -> list[tuple[CellReading, ...]]:
        """Partition readings into contiguous micro-batches of size batch_size."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        ordered = list(readings)
        return [
            tuple(ordered[idx : idx + batch_size])
            for idx in range(0, len(ordered), batch_size)
        ]

    def shard_by_canonical_key(
        self,
        readings: Sequence[CellReading],
        shard_count: int | None = None,
    ) -> list[ShardPartition]:
        """Deterministically route readings to shards by canonical key hash."""
        count = self._config.shard_count if shard_count is None else shard_count
        if count <= 0:
            raise ValueError("shard_count must be positive")
        buckets: list[list[CellReading]] = [[] for _ in range(count)]
        for reading in readings:
            key = canonical_reading_key(reading)
            key_bytes = f"{key[0]}:{key[1]}:{key[2]}".encode("utf-8")
            digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
            shard_idx = int.from_bytes(digest, "big") % count
            buckets[shard_idx].append(reading)

        partitions: list[ShardPartition] = []
        for idx, bucket in enumerate(buckets):
            bucket.sort(key=canonical_reading_key)
            partitions.append(
                ShardPartition(
                    shard_id=idx,
                    shard_count=count,
                    readings=tuple(bucket),
                )
            )
        return partitions

    def group_by_bank(
        self,
        readings: Sequence[CellReading],
    ) -> dict[str, tuple[CellReading, ...]]:
        """Group active readings deterministically by electrolytic cell bank."""
        grouped: dict[str, list[CellReading]] = {}
        for reading in readings:
            grouped.setdefault(reading.cell_bank, []).append(reading)
        return {
            bank: tuple(sorted(items, key=canonical_reading_key))
            for bank, items in sorted(grouped.items())
        }
