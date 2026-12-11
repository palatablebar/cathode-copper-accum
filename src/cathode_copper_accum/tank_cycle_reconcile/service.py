"""Tank-cycle peel-rate reconciliation service.

Public entry point for the 槽次 (tank-cycle) workflows described in the incident:

* ``register_cycle`` — declare a cycle window and its cells/slot expectations;
* ``upload`` — accept one idempotent, out-of-order, resumable chunk;
* ``status`` — live staging statistics PLUS the ledger's last settled result
  (the books keep the previous cycle's value until the current cycle settles);
* ``plan_cohorts`` — load-aware compatibility grouping with persisted basis;
* ``finalize`` — settle only when collection is complete, publishing the
  cohort-safe per-cell peel report and the grouping decision;
* ``compute_whole_report`` — the one-shot 整槽上报 reference used for parity.

Restart safety: every accepted upload envelope is persisted to SQLite; a new
service instance over the same file rebuilds the canonical session and replays
idempotent upload keys without double counting.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from cathode_copper_accum.cellhouse_slice.contracts import CellReading
from cathode_copper_accum.cellhouse_slice.service import CellhouseSliceService, parse_cell_reading

from .contracts import (
    CYCLE_COLLECTING,
    CYCLE_SETTLED,
    LEDGER_SOURCE_CURRENT,
    LEDGER_SOURCE_NONE,
    LEDGER_SOURCE_PREVIOUS,
    REASON_OVERDUE,
    CycleConflictError,
    CycleIncompleteError,
    CycleObservation,
    CycleSettlement,
    CycleSpec,
    CycleStatus,
    CycleUploadReceipt,
    CohortPolicy,
    CycleNotFoundError,
    GroupingDecision,
)
from .planner import assignment_map, build_cell_profiles, plan_grouping
from .reducer import (
    build_cell_results,
    build_contamination,
    build_report,
    compute_naive_mixed_peel,
)
from .store import CycleSessionStore


@dataclass
class _Processed:
    observations: dict[tuple[str, int, str], CycleObservation]
    empty_frame_slots: dict[str, set[int]]
    audit_counts: dict[str, int]
    events: list[dict[str, Any]]


@dataclass
class _Session:
    spec: CycleSpec
    observations: dict[tuple[str, int, str], CycleObservation] = field(default_factory=dict)
    empty_frame_slots: dict[str, set[int]] = field(default_factory=dict)
    receipts: list[CycleUploadReceipt] = field(default_factory=list)
    settled: bool = False
    report: Any = None
    decision: GroupingDecision | None = None


def parse_cycle_observation(item: CellReading | Mapping[str, Any] | CycleObservation) -> CycleObservation:
    """Parse a raw upload row, carrying optional cycle cell metadata."""
    if isinstance(item, CycleObservation):
        return item
    if isinstance(item, CellReading):
        return CycleObservation(reading=item, cell_id=item.cell_bank)
    raw = dict(item)
    reading = parse_cell_reading(raw)
    cell_id = str(raw.get("cell_id") or raw.get("cell_bank") or reading.cell_bank)
    if cell_id != reading.cell_bank:
        # Align the canonical reduction key namespace with the cycle cell id.
        reading = replace(reading, cell_bank=cell_id)
    cell_class = raw.get("cell_class") or raw.get("generation")
    age = raw.get("cell_age_days")
    band = raw.get("current_band")
    return CycleObservation(
        reading=reading,
        cell_id=cell_id,
        cell_class=None if cell_class is None else str(cell_class),
        cell_age_days=None if age is None else int(age),
        current_band=None if band is None else str(band),
    )


def _audit_sort_key(event: Mapping[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(event.get("reason", "")),
        str(event.get("cell_id", "")),
        int(event.get("cathode_slot", -1) if event.get("cathode_slot") is not None else -1),
        str(event.get("reading_id", "")),
    )


class TankCycleReconcileService:
    """Thread-safe reconciliation of resumable tank-cycle peel uploads."""

    def __init__(
        self,
        db_path: str = ":memory:",
        store: CycleSessionStore | None = None,
        policy: CohortPolicy | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._policy = policy or CohortPolicy()
        self._slicer = CellhouseSliceService()
        self._store = store if store is not None else CycleSessionStore(db_path)
        self._owns_store = store is None
        self._sessions: dict[str, _Session] = {}

    # ---- lifecycle --------------------------------------------------------

    @property
    def policy(self) -> CohortPolicy:
        return self._policy

    @property
    def store(self) -> CycleSessionStore:
        return self._store

    def close(self) -> None:
        with self._lock:
            if self._owns_store:
                self._store.close()

    # ---- registration -----------------------------------------------------

    def register_cycle(self, spec: CycleSpec | Mapping[str, Any]) -> CycleSpec:
        """Register (or idempotently re-register) a tank cycle specification."""
        cycle_spec = spec if isinstance(spec, CycleSpec) else CycleSpec.from_dict(spec)
        spec_json = json.dumps(cycle_spec.to_dict(), sort_keys=True, ensure_ascii=False)
        with self._lock:
            row = self._store.get_spec_row(cycle_spec.cycle_id)
            if row is None:
                self._store.upsert_spec(cycle_spec.cycle_id, spec_json)
                self._sessions[cycle_spec.cycle_id] = _Session(spec=cycle_spec)
            else:
                # Raises CycleConflictError on a different specification.
                self._store.upsert_spec(cycle_spec.cycle_id, spec_json)
                if cycle_spec.cycle_id not in self._sessions:
                    self._load_session(cycle_spec.cycle_id)
            return cycle_spec

    register = register_cycle
    create_cycle = register_cycle

    # ---- intake -----------------------------------------------------------

    def _process_items(self, spec: CycleSpec, raw_items: Sequence[Any]) -> _Processed:
        enriched = [parse_cycle_observation(item) for item in raw_items]
        sliced = self._slicer.ingest_batch(
            "tank-cycle-core",
            [obs.reading for obs in enriched],
            cutoff_ts=spec.window_end_ts,
        )
        by_reading_id: dict[str, CycleObservation] = {}
        for obs in enriched:
            by_reading_id.setdefault(obs.reading.reading_id, obs)

        events: list[dict[str, Any]] = []
        audit_counts: dict[str, int] = defaultdict(int)
        empty_frames: dict[str, set[int]] = defaultdict(set)

        for rejection in sliced.rejections:
            event = {
                "reason": rejection.reason,
                "reading_id": rejection.reading_id,
                "cell_id": rejection.cell_bank,
                "cathode_slot": rejection.cathode_slot,
            }
            events.append(event)
            audit_counts[rejection.reason] += 1
            if rejection.reason in ("padding_mask", "cell_offline"):
                empty_frames[rejection.cell_bank].add(int(rejection.cathode_slot))

        observations: dict[tuple[str, int, str], CycleObservation] = {}
        for reading in sliced.active_readings:
            obs = by_reading_id.get(reading.reading_id) or CycleObservation(
                reading=reading, cell_id=reading.cell_bank
            )
            if reading.harvest_ts < spec.window_start_ts:
                event = {
                    "reason": REASON_OVERDUE,
                    "reading_id": reading.reading_id,
                    "cell_id": obs.cell_id,
                    "cathode_slot": int(reading.cathode_slot),
                    "harvest_ts": float(reading.harvest_ts),
                    "window_start_ts": spec.window_start_ts,
                }
                events.append(event)
                audit_counts[REASON_OVERDUE] += 1
                continue
            observations[reading.canonical_key()] = obs

        return _Processed(observations, dict(empty_frames), dict(audit_counts), events)

    def _build_session_from_store(self, cycle_id: str) -> _Session:
        row = self._store.get_spec_row(cycle_id)
        if row is None:
            raise CycleNotFoundError(f"cycle {cycle_id!r} is not registered")
        spec = CycleSpec.from_dict(json.loads(str(row["spec_json"])))
        session = _Session(spec=spec, settled=str(row["status"]) == CYCLE_SETTLED)
        for upload_row in self._store.list_uploads(cycle_id):
            payload_rows = json.loads(str(upload_row["payload_json"]))
            processed = self._process_items(spec, payload_rows)
            for key, obs in processed.observations.items():
                session.observations.setdefault(key, obs)
            for cell_id, slots in processed.empty_frame_slots.items():
                session.empty_frame_slots.setdefault(cell_id, set()).update(slots)
            receipt = CycleUploadReceipt.from_dict(json.loads(str(upload_row["receipt_json"])))
            session.receipts.append(receipt)
        if session.settled and row.get("published_report_json"):
            session.report = _report_from_json(row["published_report_json"])
            if row.get("decision_json"):
                session.decision = GroupingDecision.from_dict(json.loads(str(row["decision_json"])))
        return session

    def _load_session(self, cycle_id: str) -> _Session:
        cached = self._sessions.get(cycle_id)
        if cached is not None:
            return cached
        session = self._build_session_from_store(cycle_id)
        self._sessions[cycle_id] = session
        return session

    def _reload_session(self, cycle_id: str) -> _Session:
        """Rebuild the session from the durable upload log (cross-worker safe)."""
        session = self._build_session_from_store(cycle_id)
        self._sessions[cycle_id] = session
        return session

    def upload(
        self,
        cycle_id: str,
        readings: Sequence[CellReading | Mapping[str, Any]],
        upload_key: str | None = None,
        *,
        batch_key: str | None = None,
        chunk_seq: int = 0,
        idempotency_key: str | None = None,
    ) -> CycleUploadReceipt:
        """Apply one idempotent upload chunk to a cycle session.

        The idempotency key may be passed positionally as ``upload_key``, via
        the ``idempotency_key`` alias, or as ``batch_key``; callers integrating
        with the existing batch-commit vocabulary can therefore omit a separate
        upload key.
        """
        key = str(upload_key or idempotency_key or batch_key or "").strip()
        if not key:
            raise ValueError("upload_key (or batch_key) is required")
        effective_batch_key = str(batch_key or key)
        with self._lock:
            session = self._load_session(cycle_id)
            existing = self._store.get_upload(key)
            if existing is not None:
                stored_receipt = CycleUploadReceipt.from_dict(json.loads(str(existing["receipt_json"])))
                if not any(r.upload_key == key for r in session.receipts):
                    session.receipts.append(stored_receipt)
                # Idempotent replay: the stored envelope is unchanged and nothing
                # is applied again; report the replay marker to the caller.
                return replace(
                    stored_receipt,
                    upload_key=key,
                    replayed=True,
                    applied_count=0,
                    duplicate_cycle_count=0,
                )

            processed = self._process_items(session.spec, readings)
            events = list(processed.events)
            applied_keys: list[str] = []
            duplicate_cycle = 0
            for key_tuple, obs in processed.observations.items():
                key_str = f"{key_tuple[0]}:{key_tuple[1]}:{key_tuple[2]}"
                if key_tuple in session.observations:
                    duplicate_cycle += 1
                    events.append(
                        {
                            "reason": "duplicate_cycle_reading",
                            "reading_id": key_tuple[2],
                            "cell_id": key_tuple[0],
                            "cathode_slot": key_tuple[1],
                        }
                    )
                    continue
                session.observations[key_tuple] = obs
                applied_keys.append(key_str)
            for cell_id, slots in processed.empty_frame_slots.items():
                session.empty_frame_slots.setdefault(cell_id, set()).update(slots)

            completeness, per_cell, missing = self._completeness(session)
            receipt = CycleUploadReceipt(
                upload_key=key,
                cycle_id=cycle_id,
                batch_key=effective_batch_key,
                chunk_seq=int(chunk_seq),
                replayed=False,
                applied_count=len(applied_keys),
                duplicate_cycle_count=duplicate_cycle,
                rejected=tuple(sorted(events, key=_audit_sort_key)),
                applied_keys=tuple(sorted(applied_keys)),
                total_observations=len(session.observations),
                complete=completeness,
                completeness=per_cell,
                revision=len(session.receipts) + 1,
            )

            payload_rows = self._json_safe_rows(readings)
            self._store.insert_upload(
                upload_key=key,
                cycle_id=cycle_id,
                batch_key=receipt.batch_key,
                chunk_seq=int(chunk_seq),
                payload_json=json.dumps(payload_rows, ensure_ascii=False, default=str),
                receipt_json=json.dumps(receipt.to_dict(), ensure_ascii=False, sort_keys=True),
            )
            session.receipts.append(receipt)
            return receipt

    upload_batch = upload
    upload_cycle_batch = upload
    ingest_cycle_batch = upload

    # ---- views ------------------------------------------------------------

    def _completeness(self, session: _Session) -> tuple[bool, dict[str, bool], dict[str, list[int]]]:
        observed_slots: dict[str, set[int]] = defaultdict(set)
        for obs in session.observations.values():
            observed_slots[obs.cell_id].add(int(obs.reading.cathode_slot))

        per_cell: dict[str, bool] = {}
        missing: dict[str, list[int]] = {}
        for spec_cell in session.spec.cells:
            expected = {int(s) for s in spec_cell.expected_slots} - {
                int(s) for s in spec_cell.empty_slots
            }
            cell_missing = sorted(expected - observed_slots.get(spec_cell.cell_id, set()))
            has_data = bool(observed_slots.get(spec_cell.cell_id))
            per_cell[spec_cell.cell_id] = has_data and not cell_missing
            missing[spec_cell.cell_id] = cell_missing
        for cell_id in observed_slots:
            per_cell.setdefault(cell_id, True)
            missing.setdefault(cell_id, [])
        complete = bool(per_cell) and all(per_cell.values())
        return complete, per_cell, missing

    @staticmethod
    def _observations_by_cell(session: _Session) -> dict[str, list[CycleObservation]]:
        by_cell: dict[str, list[CycleObservation]] = defaultdict(list)
        for obs in session.observations.values():
            by_cell[obs.cell_id].append(obs)
        return dict(by_cell)

    @staticmethod
    def _empty_frames(session: _Session) -> dict[str, tuple[int, ...]]:
        return {cell_id: tuple(sorted(slots)) for cell_id, slots in session.empty_frame_slots.items()}

    @staticmethod
    def _audit_counts(receipts: Sequence[CycleUploadReceipt]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for receipt in receipts:
            for event in receipt.rejected:
                counts[str(event.get("reason", "unknown"))] += 1
        return dict(sorted(counts.items()))

    def _ledger_peel_view(self, session: _Session) -> dict[str, dict[str, Any]]:
        row = self._store.get_spec_row(session.spec.cycle_id)
        cell_ids = sorted(
            {c.cell_id for c in session.spec.cells}
            | {obs.cell_id for obs in session.observations.values()}
        )
        if row is not None and str(row["status"]) == CYCLE_SETTLED and row.get("published_report_json"):
            report = _report_from_json(row["published_report_json"])
            return {
                cell.cell_id: {
                    "peel_rate": cell.peel_rate,
                    "cycle_id": session.spec.cycle_id,
                    "source": LEDGER_SOURCE_CURRENT,
                    "cell_class": cell.cell_class,
                    "cohort_id": cell.cohort_id,
                }
                for cell in report.cells
            }
        view: dict[str, dict[str, Any]] = {}
        for cell_id in cell_ids:
            last = self._store.latest_cell_result(cell_id, exclude_cycle_id=session.spec.cycle_id)
            if last is None:
                view[cell_id] = {
                    "peel_rate": None,
                    "cycle_id": None,
                    "source": LEDGER_SOURCE_NONE,
                    "cell_class": None,
                    "cohort_id": None,
                }
            else:
                view[cell_id] = {
                    "peel_rate": str(last["peel_rate"]),
                    "cycle_id": str(last["cycle_id"]),
                    "source": LEDGER_SOURCE_PREVIOUS,
                    "settled_at": float(last["settled_at"]),
                    "cell_class": None,
                    "cohort_id": None,
                }
        return view

    def status(self, cycle_id: str) -> CycleStatus:
        """Return staging statistics plus the ledger's current book values."""
        with self._lock:
            session = self._load_session(cycle_id)
            complete, per_cell, missing = self._completeness(session)
            by_cell = self._observations_by_cell(session)
            staging = build_cell_results(
                session.spec, by_cell, self._empty_frames(session), self._policy
            )
            ledger_peel = self._ledger_peel_view(session)
            row = self._store.get_spec_row(cycle_id)
            published = None
            if session.settled and session.report is not None:
                published = session.report.to_dict()
            elif row is not None and row.get("published_report_json"):
                published = _report_from_json(str(row["published_report_json"])).to_dict()
            return CycleStatus(
                cycle_id=cycle_id,
                status=CYCLE_SETTLED if session.settled else CYCLE_COLLECTING,
                spec=session.spec.to_dict(),
                complete=complete,
                completeness=per_cell,
                missing=missing,
                staging=staging,
                ledger_peel=ledger_peel,
                published_report=published,
                uploads=[receipt.to_dict() for receipt in session.receipts],
                audit_counts=self._audit_counts(session.receipts),
                revision=len(session.receipts),
            )

    get_status = status
    get_cycle = status
    resume = status

    # ---- grouping decision -------------------------------------------------

    def plan_cohorts(
        self,
        cycle_id: str,
        load_factor: float | None = None,
        *,
        pending_count: int | None = None,
        compute_capacity: int | None = None,
        now: float | None = None,
    ) -> GroupingDecision:
        """Preview the load-aware cohort grouping decision without settling."""
        with self._lock:
            session = self._reload_session(cycle_id)
            profiles = build_cell_profiles(
                session.spec, self._observations_by_cell(session), self._policy
            )
            return plan_grouping(
                profiles,
                load_factor=load_factor,
                policy=self._policy,
                cycle_id=cycle_id,
                pending_count=pending_count,
                compute_capacity=compute_capacity,
                now=now,
            )

    plan_grouping = plan_cohorts
    decide_cohorts = plan_cohorts

    # ---- settlement --------------------------------------------------------

    def _assemble_settlement(
        self,
        spec: CycleSpec,
        observations_by_cell: dict[str, list[CycleObservation]],
        empty_frames: dict[str, tuple[int, ...]],
        audit_counts: dict[str, int],
        *,
        load_factor: float | None,
        pending_count: int | None,
        compute_capacity: int | None,
        now: float | None,
        persist: bool,
    ) -> CycleSettlement:
        profiles = build_cell_profiles(spec, observations_by_cell, self._policy)
        decision = plan_grouping(
            profiles,
            load_factor=load_factor,
            policy=self._policy,
            cycle_id=spec.cycle_id,
            pending_count=pending_count,
            compute_capacity=compute_capacity,
            now=now,
        )
        assignment = assignment_map(decision)
        naive_mixed = compute_naive_mixed_peel(observations_by_cell)
        results = build_cell_results(
            spec, observations_by_cell, empty_frames, self._policy, assignment
        )
        contamination = build_contamination(results, naive_mixed, assignment)
        settled_at = now if now is not None else _time_now()
        report = build_report(
            spec, results, contamination, audit_counts,
            status=CYCLE_SETTLED, settled_at=settled_at,
        )
        ledger_peel = {
            cell.cell_id: {
                "peel_rate": cell.peel_rate,
                "cycle_id": spec.cycle_id,
                "source": LEDGER_SOURCE_CURRENT,
                "cell_class": cell.cell_class,
                "cohort_id": cell.cohort_id,
            }
            for cell in results
        }
        if persist:
            self._store.save_settlement(
                spec.cycle_id,
                json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
                json.dumps(decision.to_dict(), ensure_ascii=False, sort_keys=True),
                report.report_digest,
                [cell.to_dict() for cell in results],
            )
        return CycleSettlement(
            cycle_id=spec.cycle_id,
            settled=True,
            status=CYCLE_SETTLED,
            complete=True,
            missing={},
            report=report,
            decision=decision,
            ledger_peel=ledger_peel,
            message="cycle_settled_with_cohort_basis",
        )

    def finalize(
        self,
        cycle_id: str,
        load_factor: float | None = None,
        *,
        pending_count: int | None = None,
        compute_capacity: int | None = None,
        strict: bool = False,
        now: float | None = None,
    ) -> CycleSettlement:
        """Settle a complete cycle; incomplete cycles keep the previous ledger result."""
        with self._lock:
            # Settle from the durable upload log so uploads handled by other
            # worker threads/process instances are all included.
            session = self._reload_session(cycle_id)
            complete, _per_cell, missing = self._completeness(session)
            ledger_before = self._ledger_peel_view(session)
            if not complete:
                if strict:
                    raise CycleIncompleteError(
                        f"cycle {cycle_id!r} collection incomplete; ledger keeps last result",
                        missing=missing,
                    )
                return CycleSettlement(
                    cycle_id=cycle_id,
                    settled=False,
                    status=CYCLE_COLLECTING,
                    complete=False,
                    missing=missing,
                    report=None,
                    decision=None,
                    ledger_peel=ledger_before,
                    message="cycle_not_complete_ledger_keeps_last_result",
                )

            settlement = self._assemble_settlement(
                session.spec,
                self._observations_by_cell(session),
                self._empty_frames(session),
                self._audit_counts(session.receipts),
                load_factor=load_factor,
                pending_count=pending_count,
                compute_capacity=compute_capacity,
                now=now,
                persist=True,
            )
            session.settled = True
            session.report = settlement.report
            session.decision = settlement.decision
            return settlement

    settle = finalize
    complete_cycle = finalize

    # ---- one-shot whole-cycle reference ------------------------------------

    def compute_whole_report(
        self,
        spec: CycleSpec | Mapping[str, Any],
        readings: Sequence[CellReading | Mapping[str, Any]],
        *,
        load_factor: float = 0.95,
        pending_count: int | None = None,
        compute_capacity: int | None = None,
        now: float | None = None,
    ) -> CycleSettlement:
        """Compute the canonical 整槽上报 report from the full cohort in one pass."""
        cycle_spec = spec if isinstance(spec, CycleSpec) else CycleSpec.from_dict(spec)
        with self._lock:
            processed = self._process_items(cycle_spec, readings)
            by_cell: dict[str, list[CycleObservation]] = defaultdict(list)
            for obs in processed.observations.values():
                by_cell[obs.cell_id].append(obs)
            return self._assemble_settlement(
                cycle_spec,
                dict(by_cell),
                processed.empty_frame_slots,
                processed.audit_counts,
                load_factor=load_factor,
                pending_count=pending_count,
                compute_capacity=compute_capacity,
                now=now,
                persist=False,
            )

    whole_report = compute_whole_report
    compute_report = compute_whole_report

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _json_safe_rows(readings: Sequence[Any]) -> list[Any]:
        rows: list[Any] = []
        for item in readings:
            if isinstance(item, CellReading):
                rows.append(item.to_dict())
            elif isinstance(item, CycleObservation):
                rows.append(item.reading.to_dict())
            else:
                rows.append(dict(item))
        return rows


def _report_from_json(raw: Any):
    from .contracts import CyclePeelReport

    if isinstance(raw, str):
        return CyclePeelReport.from_dict(json.loads(raw))
    return CyclePeelReport.from_dict(raw)


def _time_now() -> float:
    import time

    return time.time()


# Convenience alias for callers that prefer the "TankCycleService" name.
TankCycleService = TankCycleReconcileService
TankCycleSettlementService = TankCycleReconcileService
