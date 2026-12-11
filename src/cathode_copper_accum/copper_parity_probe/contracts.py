"""Data contracts for six-mode parity verification, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Reduced gradient, parameter update, and drift digest for one execution mode."""

    mode: str
    active_count: int
    grad_digest: str
    grad_bias_sum: str
    grad_weight_sums: tuple[str, ...]
    updated_bias: str
    updated_weights: tuple[str, ...]
    drift_weights: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "active_count": self.active_count, "grad_digest": self.grad_digest,
            "grad_bias_sum": self.grad_bias_sum, "grad_weight_sums": list(self.grad_weight_sums),
            "updated_bias": self.updated_bias, "updated_weights": list(self.updated_weights),
            "drift_weights": dict(self.drift_weights),
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Aggregated six-mode equivalence verification report."""

    all_equivalent: bool
    max_grad_abs_diff: str
    max_weight_abs_diff: str
    reference_mode: str
    modes: tuple[ModeParitySnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_equivalent": self.all_equivalent, "max_grad_abs_diff": self.max_grad_abs_diff,
            "max_weight_abs_diff": self.max_weight_abs_diff, "reference_mode": self.reference_mode,
            "modes": [item.to_dict() for item in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end verification report for parity, idempotency, retraction, and rollback."""

    all_passed: bool
    six_mode_parity_ok: bool
    idempotent_replay_ok: bool
    payload_conflict_rejected: bool
    retraction_exact_match: bool
    rollback_restored_epoch: int
    new_fencing_token: int
    purged_staged_count: int
    stale_grad_fence_rejected: bool
    stale_drift_fence_rejected: bool
    stale_ledger_fence_rejected: bool
    quarantine_cleared_on_rollback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed, "six_mode_parity_ok": self.six_mode_parity_ok,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "payload_conflict_rejected": self.payload_conflict_rejected,
            "retraction_exact_match": self.retraction_exact_match,
            "rollback_restored_epoch": self.rollback_restored_epoch,
            "new_fencing_token": self.new_fencing_token, "purged_staged_count": self.purged_staged_count,
            "stale_grad_fence_rejected": self.stale_grad_fence_rejected,
            "stale_drift_fence_rejected": self.stale_drift_fence_rejected,
            "stale_ledger_fence_rejected": self.stale_ledger_fence_rejected,
            "quarantine_cleared_on_rollback": self.quarantine_cleared_on_rollback,
        }


@dataclass(frozen=True)
class MemoryBenchReport:
    """Streaming throughput, tail latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float
    linear_bound_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items, "batches": self.batches, "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3), "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
            "linear_bound_ok": self.linear_bound_ok,
        }
