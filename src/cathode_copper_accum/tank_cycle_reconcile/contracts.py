"""Data contracts for tank-cycle (槽次) copper-nodule peel-rate reconciliation.

A *tank cycle* (``cycle_id`` / 槽次) is one harvest-and-report window for a set
of electrolytic cells (槽, identified by ``cell_id`` and normally carried by
``CellReading.cell_bank``).  Telemetry reaches the service as asynchronous,
out-of-order, resumable uploads; the contracts below keep the canonical
per-slot peel statistics, the completeness gate, the load-aware cohort grouping
decision and its auditable basis, and the settled cycle report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Mapping, Sequence

# Fixed-precision conventions shared with the rest of the pipeline.
PEEL_QUANT = Decimal("0.000001")          # published peel rate (6 dp, matches source)
PEEL_FULL_QUANT = Decimal("0.000000000001")  # retained exact-ish mean (12 dp)
CD_QUANT = Decimal("0.01")
SUM_QUANT = Decimal("1e-18")
DECIMAL_PRECISION = 32

# Cell generation / current-regime classes.  "legacy" is the high-current old
# tank population that must never be pooled with brand-new tanks.
CELL_CLASS_NEW = "new"
CELL_CLASS_STANDARD = "standard"
CELL_CLASS_LEGACY = "legacy"
CELL_CLASS_VALUES: tuple[str, ...] = (
    CELL_CLASS_NEW,
    CELL_CLASS_STANDARD,
    CELL_CLASS_LEGACY,
)

CYCLE_COLLECTING = "collecting"
CYCLE_SETTLED = "settled"

LEDGER_SOURCE_PREVIOUS = "previous_cycle"
LEDGER_SOURCE_CURRENT = "current_cycle"
LEDGER_SOURCE_NONE = "none"

# Audit reason codes (cycle layer extends cellhouse_slice rejection reasons).
REASON_PADDING = "padding_mask"
REASON_OFFLINE = "cell_offline"
REASON_NON_FINITE = "non_finite_metric"
REASON_SENTINEL = "sentinel_metric"
REASON_FUTURE = "future_harvest_cutoff"
REASON_DUPLICATE_WITHIN = "duplicate_reading_key"
REASON_OVERDUE = "overdue_sample"
REASON_DUPLICATE_CYCLE = "duplicate_cycle_reading"


class TankCycleError(RuntimeError):
    """Base class for tank-cycle reconciliation failures."""


class CycleNotFoundError(TankCycleError):
    """Raised when an operation references an unregistered cycle."""


class CycleConflictError(TankCycleError):
    """Raised when a cycle is re-registered with a different specification."""


class CycleIncompleteError(TankCycleError):
    """Raised by strict finalization before every expected slot is collected."""

    def __init__(self, message: str, *, missing: Mapping[str, Sequence[int]] | None = None) -> None:
        super().__init__(message)
        self.missing: dict[str, list[int]] = {
            str(k): list(v) for k, v in (missing or {}).items()
        }


def _as_str_tuple(values: Any) -> tuple[str, ...]:
    if values is None:
        return ()
    return tuple(str(v) for v in values)


def _as_int_tuple(values: Any) -> tuple[int, ...]:
    if values is None:
        return ()
    out = tuple(int(v) for v in values)
    return tuple(sorted(set(out)))


@dataclass(frozen=True)
class CohortPolicy:
    """Configuration for compatibility gating and load-aware cohort joining."""

    merge_load_threshold: float = 0.80
    current_band_width: Decimal = Decimal("20")
    legacy_current_min: Decimal = Decimal("330.0")
    new_current_max: Decimal = Decimal("275.0")
    max_group_size: int = 12
    require_same_dosing: bool = True
    peel_quant: Decimal = PEEL_QUANT

    def to_dict(self) -> dict[str, Any]:
        return {
            "merge_load_threshold": self.merge_load_threshold,
            "current_band_width": str(self.current_band_width),
            "legacy_current_min": str(self.legacy_current_min),
            "new_current_max": str(self.new_current_max),
            "max_group_size": self.max_group_size,
            "require_same_dosing": self.require_same_dosing,
            "peel_quant": str(self.peel_quant),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "CohortPolicy":
        raw = raw or {}
        return cls(
            merge_load_threshold=float(raw.get("merge_load_threshold", 0.80)),
            current_band_width=Decimal(str(raw.get("current_band_width", "20"))),
            legacy_current_min=Decimal(str(raw.get("legacy_current_min", "330.0"))),
            new_current_max=Decimal(str(raw.get("new_current_max", "275.0"))),
            max_group_size=int(raw.get("max_group_size", 12)),
            require_same_dosing=bool(raw.get("require_same_dosing", True)),
            peel_quant=Decimal(str(raw.get("peel_quant", str(PEEL_QUANT)))),
        )


@dataclass(frozen=True)
class CellCycleSpec:
    """Declared identity and completeness expectations for one electrolytic cell (槽)."""

    cell_id: str
    cell_class: str = CELL_CLASS_STANDARD
    expected_slots: tuple[int, ...] = ()
    empty_slots: tuple[int, ...] = ()
    current_band: str | None = None
    dosing_version: str | None = None

    def normalized_class(self) -> str:
        return str(self.cell_class or CELL_CLASS_STANDARD).strip().lower()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "cell_class": self.cell_class,
            "expected_slots": list(self.expected_slots),
            "empty_slots": list(self.empty_slots),
            "current_band": self.current_band,
            "dosing_version": self.dosing_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CellCycleSpec":
        cell_id = str(raw.get("cell_id") or raw.get("cell_bank") or "").strip()
        if not cell_id:
            raise ValueError("cell spec requires cell_id")
        return cls(
            cell_id=cell_id,
            cell_class=str(raw.get("cell_class") or raw.get("generation") or CELL_CLASS_STANDARD),
            expected_slots=_as_int_tuple(raw.get("expected_slots")),
            empty_slots=_as_int_tuple(raw.get("empty_slots")),
            current_band=None if raw.get("current_band") is None else str(raw["current_band"]),
            dosing_version=None if raw.get("dosing_version") is None else str(raw["dosing_version"]),
        )


@dataclass(frozen=True)
class CycleSpec:
    """One tank-cycle (槽次) harvest window and its declared cell roster."""

    cycle_id: str
    window_start_ts: float
    window_end_ts: float
    cells: tuple[CellCycleSpec, ...] = ()
    dosing_version: str = "dose-v1.0"
    collect_deadline_ts: float | None = None
    note: str = ""

    def cell_spec(self, cell_id: str) -> CellCycleSpec | None:
        for cell in self.cells:
            if cell.cell_id == cell_id:
                return cell
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "dosing_version": self.dosing_version,
            "collect_deadline_ts": self.collect_deadline_ts,
            "note": self.note,
            "cells": [cell.to_dict() for cell in self.cells],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CycleSpec":
        cycle_id = str(raw.get("cycle_id") or raw.get("cycle") or "").strip()
        if not cycle_id:
            raise ValueError("cycle spec requires cycle_id")
        start = float(raw["window_start_ts"])
        end = float(raw["window_end_ts"])
        if end < start:
            raise ValueError("window_end_ts must be >= window_start_ts")
        cells_raw = raw.get("cells") or ()
        cells = tuple(CellCycleSpec.from_dict(item) for item in cells_raw)
        ids = [c.cell_id for c in cells]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate cell_id in cycle {cycle_id}: {ids}")
        deadline = raw.get("collect_deadline_ts")
        return cls(
            cycle_id=cycle_id,
            window_start_ts=start,
            window_end_ts=end,
            cells=cells,
            dosing_version=str(raw.get("dosing_version") or "dose-v1.0"),
            collect_deadline_ts=None if deadline is None else float(deadline),
            note=str(raw.get("note") or ""),
        )


@dataclass(frozen=True)
class CycleObservation:
    """A canonical active reading plus cycle-layer cell metadata."""

    reading: Any  # CellReading
    cell_id: str
    cell_class: str | None = None
    cell_age_days: int | None = None
    current_band: str | None = None


@dataclass(frozen=True)
class BasisFactor:
    """One machine- and human-readable compatibility/decision evidence item."""

    name: str
    expected: str
    actual: str
    compatible: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expected": self.expected,
            "actual": self.actual,
            "compatible": self.compatible,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BasisFactor":
        return cls(
            name=str(raw["name"]),
            expected=str(raw.get("expected", "")),
            actual=str(raw.get("actual", "")),
            compatible=bool(raw.get("compatible", False)),
            detail=str(raw.get("detail", "")),
        )


@dataclass(frozen=True)
class CohortGroup:
    """A set of cells allowed to be reduced together under one compute cohort."""

    cohort_id: str
    compatibility_key: str
    cell_ids: tuple[str, ...]
    cell_class: str
    dosing_version: str
    current_band: str
    mean_current_density: str
    joint_compute: bool
    reason_code: str
    rationale: str
    basis: tuple[BasisFactor, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "compatibility_key": self.compatibility_key,
            "cell_ids": list(self.cell_ids),
            "cell_class": self.cell_class,
            "dosing_version": self.dosing_version,
            "current_band": self.current_band,
            "mean_current_density": self.mean_current_density,
            "joint_compute": self.joint_compute,
            "reason_code": self.reason_code,
            "rationale": self.rationale,
            "basis": [item.to_dict() for item in self.basis],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CohortGroup":
        return cls(
            cohort_id=str(raw["cohort_id"]),
            compatibility_key=str(raw["compatibility_key"]),
            cell_ids=_as_str_tuple(raw.get("cell_ids")),
            cell_class=str(raw.get("cell_class", "")),
            dosing_version=str(raw.get("dosing_version", "")),
            current_band=str(raw.get("current_band", "")),
            mean_current_density=str(raw.get("mean_current_density", "0")),
            joint_compute=bool(raw.get("joint_compute", False)),
            reason_code=str(raw.get("reason_code", "")),
            rationale=str(raw.get("rationale", "")),
            basis=tuple(BasisFactor.from_dict(item) for item in raw.get("basis", ())),
        )


@dataclass(frozen=True)
class GroupingDecision:
    """Deterministic load-aware decision of which tanks compute together, with basis."""

    cycle_id: str
    load_factor: float
    load_inputs: dict[str, Any]
    merge_enabled: bool
    policy: dict[str, Any]
    groups: tuple[CohortGroup, ...]
    separations: tuple[dict[str, Any], ...]
    rationale: str
    decision_digest: str
    created_at: float

    def cohort_of(self, cell_id: str) -> CohortGroup | None:
        for group in self.groups:
            if cell_id in group.cell_ids:
                return group
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "load_factor": self.load_factor,
            "load_inputs": dict(self.load_inputs),
            "merge_enabled": self.merge_enabled,
            "policy": dict(self.policy),
            "groups": [group.to_dict() for group in self.groups],
            "separations": [dict(item) for item in self.separations],
            "rationale": self.rationale,
            "decision_digest": self.decision_digest,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GroupingDecision":
        return cls(
            cycle_id=str(raw["cycle_id"]),
            load_factor=float(raw.get("load_factor", 0.0)),
            load_inputs=dict(raw.get("load_inputs", {})),
            merge_enabled=bool(raw.get("merge_enabled", False)),
            policy=dict(raw.get("policy", {})),
            groups=tuple(CohortGroup.from_dict(item) for item in raw.get("groups", ())),
            separations=tuple(dict(item) for item in raw.get("separations", ())),
            rationale=str(raw.get("rationale", "")),
            decision_digest=str(raw.get("decision_digest", "")),
            created_at=float(raw.get("created_at", 0.0)),
        )


@dataclass(frozen=True)
class CellPeelResult:
    """Canonical peel-rate result for one cell (槽) within a settled cycle."""

    cell_id: str
    cell_class: str
    dosing_version: str
    registered: bool
    slot_count: int
    observation_count: int
    empty_slot_count: int
    missing_slots: tuple[int, ...]
    complete: bool
    sum_peel_rate: str
    peel_rate: str
    peel_rate_full: str
    mean_current_density: str
    cohort_id: str | None = None
    cohort_reason: str | None = None
    basis: tuple[BasisFactor, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "cell_class": self.cell_class,
            "dosing_version": self.dosing_version,
            "registered": self.registered,
            "slot_count": self.slot_count,
            "observation_count": self.observation_count,
            "empty_slot_count": self.empty_slot_count,
            "missing_slots": list(self.missing_slots),
            "complete": self.complete,
            "sum_peel_rate": self.sum_peel_rate,
            "peel_rate": self.peel_rate,
            "peel_rate_full": self.peel_rate_full,
            "mean_current_density": self.mean_current_density,
            "cohort_id": self.cohort_id,
            "cohort_reason": self.cohort_reason,
            "basis": [item.to_dict() for item in self.basis],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CellPeelResult":
        return cls(
            cell_id=str(raw["cell_id"]),
            cell_class=str(raw.get("cell_class", "standard")),
            dosing_version=str(raw.get("dosing_version", "")),
            registered=bool(raw.get("registered", True)),
            slot_count=int(raw.get("slot_count", 0)),
            observation_count=int(raw.get("observation_count", 0)),
            empty_slot_count=int(raw.get("empty_slot_count", 0)),
            missing_slots=_as_int_tuple(raw.get("missing_slots")),
            complete=bool(raw.get("complete", False)),
            sum_peel_rate=str(raw.get("sum_peel_rate", "0")),
            peel_rate=str(raw.get("peel_rate", "0")),
            peel_rate_full=str(raw.get("peel_rate_full", "0")),
            mean_current_density=str(raw.get("mean_current_density", "0")),
            cohort_id=None if raw.get("cohort_id") is None else str(raw["cohort_id"]),
            cohort_reason=None if raw.get("cohort_reason") is None else str(raw["cohort_reason"]),
            basis=tuple(BasisFactor.from_dict(item) for item in raw.get("basis", ())),
        )


@dataclass(frozen=True)
class CohortContamination:
    """Counterfactual evidence: isolated new-cell rate vs naive all-tank pooling."""

    cell_id: str
    cell_class: str
    isolated_peel_rate: str
    naive_mixed_peel_rate: str
    drift_delta: str
    protected_by: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "cell_class": self.cell_class,
            "isolated_peel_rate": self.isolated_peel_rate,
            "naive_mixed_peel_rate": self.naive_mixed_peel_rate,
            "drift_delta": self.drift_delta,
            "protected_by": self.protected_by,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CohortContamination":
        return cls(
            cell_id=str(raw["cell_id"]),
            cell_class=str(raw.get("cell_class", "")),
            isolated_peel_rate=str(raw.get("isolated_peel_rate", "0")),
            naive_mixed_peel_rate=str(raw.get("naive_mixed_peel_rate", "0")),
            drift_delta=str(raw.get("drift_delta", "0")),
            protected_by=str(raw.get("protected_by", "")),
        )


@dataclass(frozen=True)
class CyclePeelReport:
    """Whole-cycle peel-rate report: the canonical reference for 整槽上报 parity."""

    cycle_id: str
    status: str
    window_start_ts: float
    window_end_ts: float
    dosing_version: str
    cells: tuple[CellPeelResult, ...]
    contamination: tuple[CohortContamination, ...]
    audit_counts: dict[str, int]
    report_digest: str
    settled_at: float | None = None

    def cell(self, cell_id: str) -> CellPeelResult | None:
        for cell in self.cells:
            if cell.cell_id == cell_id:
                return cell
        return None

    def peel_map(self) -> dict[str, str]:
        return {cell.cell_id: cell.peel_rate for cell in self.cells}

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "status": self.status,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "dosing_version": self.dosing_version,
            "cells": [cell.to_dict() for cell in self.cells],
            "contamination": [item.to_dict() for item in self.contamination],
            "audit_counts": dict(self.audit_counts),
            "report_digest": self.report_digest,
            "settled_at": self.settled_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CyclePeelReport":
        return cls(
            cycle_id=str(raw["cycle_id"]),
            status=str(raw.get("status", CYCLE_COLLECTING)),
            window_start_ts=float(raw.get("window_start_ts", 0.0)),
            window_end_ts=float(raw.get("window_end_ts", 0.0)),
            dosing_version=str(raw.get("dosing_version", "")),
            cells=tuple(CellPeelResult.from_dict(item) for item in raw.get("cells", ())),
            contamination=tuple(
                CohortContamination.from_dict(item) for item in raw.get("contamination", ())
            ),
            audit_counts={str(k): int(v) for k, v in raw.get("audit_counts", {}).items()},
            report_digest=str(raw.get("report_digest", "")),
            settled_at=None if raw.get("settled_at") is None else float(raw["settled_at"]),
        )


@dataclass(frozen=True)
class CycleUploadReceipt:
    """Idempotent receipt for one resumable cycle upload (one shard/chunk)."""

    upload_key: str
    cycle_id: str
    batch_key: str
    chunk_seq: int
    replayed: bool
    applied_count: int
    duplicate_cycle_count: int
    rejected: tuple[dict[str, Any], ...]
    applied_keys: tuple[str, ...]
    total_observations: int
    complete: bool
    completeness: dict[str, bool]
    revision: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "upload_key": self.upload_key,
            "cycle_id": self.cycle_id,
            "batch_key": self.batch_key,
            "chunk_seq": self.chunk_seq,
            "replayed": self.replayed,
            "applied_count": self.applied_count,
            "duplicate_cycle_count": self.duplicate_cycle_count,
            "rejected": [dict(item) for item in self.rejected],
            "applied_keys": list(self.applied_keys),
            "total_observations": self.total_observations,
            "complete": self.complete,
            "completeness": dict(self.completeness),
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CycleUploadReceipt":
        return cls(
            upload_key=str(raw["upload_key"]),
            cycle_id=str(raw["cycle_id"]),
            batch_key=str(raw.get("batch_key", "")),
            chunk_seq=int(raw.get("chunk_seq", 0)),
            replayed=bool(raw.get("replayed", False)),
            applied_count=int(raw.get("applied_count", 0)),
            duplicate_cycle_count=int(raw.get("duplicate_cycle_count", 0)),
            rejected=tuple(dict(item) for item in raw.get("rejected", ())),
            applied_keys=_as_str_tuple(raw.get("applied_keys")),
            total_observations=int(raw.get("total_observations", 0)),
            complete=bool(raw.get("complete", False)),
            completeness={str(k): bool(v) for k, v in raw.get("completeness", {}).items()},
            revision=int(raw.get("revision", 0)),
        )


@dataclass(frozen=True)
class CycleStatus:
    """Read model separating live staging statistics from the ledger's last result."""

    cycle_id: str
    status: str
    spec: dict[str, Any]
    complete: bool
    completeness: dict[str, bool]
    missing: dict[str, list[int]]
    staging: tuple[CellPeelResult, ...]
    ledger_peel: dict[str, dict[str, Any]]
    published_report: dict[str, Any] | None
    uploads: tuple[dict[str, Any], ...]
    audit_counts: dict[str, int]
    revision: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "status": self.status,
            "spec": dict(self.spec),
            "complete": self.complete,
            "completeness": dict(self.completeness),
            "missing": {k: list(v) for k, v in self.missing.items()},
            "staging": [cell.to_dict() for cell in self.staging],
            "ledger_peel": {k: dict(v) for k, v in self.ledger_peel.items()},
            "published_report": None if self.published_report is None else dict(self.published_report),
            "uploads": [dict(item) for item in self.uploads],
            "audit_counts": dict(self.audit_counts),
            "revision": self.revision,
        }


@dataclass(frozen=True)
class CycleSettlement:
    """Outcome of finalizing a cycle: report, grouping basis, and ledger values."""

    cycle_id: str
    settled: bool
    status: str
    complete: bool
    missing: dict[str, list[int]]
    report: CyclePeelReport | None
    decision: GroupingDecision | None
    ledger_peel: dict[str, dict[str, Any]]
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "settled": self.settled,
            "status": self.status,
            "complete": self.complete,
            "missing": {k: list(v) for k, v in self.missing.items()},
            "message": self.message,
            "report": None if self.report is None else self.report.to_dict(),
            "decision": None if self.decision is None else self.decision.to_dict(),
            "ledger_peel": {k: dict(v) for k, v in self.ledger_peel.items()},
        }
