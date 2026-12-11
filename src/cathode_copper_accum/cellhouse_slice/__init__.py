"""Electrolytic tankhouse telemetry intake, causal filtering, and shard slicing."""

from .contracts import (
    FEATURE_NAMES,
    CellReading,
    FilterRejection,
    SliceConfig,
    SlicedBatch,
    ShardPartition,
)
from .service import (
    CellhouseSliceService,
    canonical_reading_key,
    compute_batch_payload_hash,
    parse_cell_reading,
)

__all__ = [
    "FEATURE_NAMES",
    "CellReading",
    "FilterRejection",
    "SliceConfig",
    "SlicedBatch",
    "ShardPartition",
    "CellhouseSliceService",
    "canonical_reading_key",
    "compute_batch_payload_hash",
    "parse_cell_reading",
]
