"""Data contracts for the SQLite WAL tankhouse epoch and batch ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class EpochConflictError(RuntimeError):
    """Raised when optimistic epoch or fencing-token concurrency check fails."""


class BatchKeyConflictError(RuntimeError):
    """Raised when an existing batch_key is re-submitted with a different payload hash."""


@dataclass(frozen=True)
class EpochRecord:
    """Persisted checkpoint row in tank_epochs."""

    epoch_id: int
    parent_epoch_id: int | None
    fencing_token: int
    dosing_version: str
    weights_json: str
    norm_json: str
    drift_json: str
    status: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id, "parent_epoch_id": self.parent_epoch_id,
            "fencing_token": self.fencing_token, "dosing_version": self.dosing_version,
            "status": self.status, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Persisted batch commitment row in cathode_batches."""

    batch_key: str
    epoch_id: int
    payload_hash: str
    active_count: int
    grad_digest: str
    status: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key, "epoch_id": self.epoch_id,
            "payload_hash": self.payload_hash, "active_count": self.active_count,
            "grad_digest": self.grad_digest, "status": self.status, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RetractionRecord:
    """Audit record for a retracted cathode reading."""

    retraction_id: int
    batch_key: str
    reading_key: str
    epoch_id: int
    reason: str
    created_at: float
    already_retracted: bool = False


@dataclass(frozen=True)
class CommitLedgerReceipt:
    """Outcome of committing a batch into tank_epochs and cathode_batches."""

    batch_key: str
    epoch_id: int
    fencing_token: int
    replayed: bool
    payload_hash: str
    grad_digest: str


@dataclass(frozen=True)
class RollbackLedgerResult:
    """Restored epoch payload and incremented fencing token after rollback."""

    restored_epoch: EpochRecord
    previous_epoch_id: int
    new_fencing_token: int
    rolled_back_epochs: int
    rolled_back_batches: int
    reason: str


@dataclass(frozen=True)
class LedgerStateSummary:
    """Read-only summary of current ledger head and audit counts."""

    active_epoch_id: int
    fencing_token: int
    journal_mode: str
    committed_batches: int
    rolled_back_epochs: int
    retracted_cells: int
    recent_batches: tuple[BatchLedgerEntry, ...]
