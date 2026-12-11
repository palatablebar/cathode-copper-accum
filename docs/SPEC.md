# Technical Specification: cathode-copper-accum

## 1. Runtime and Dependency Contract

- **Language**: Python 3.11+ standard library only (`sqlite3`, `decimal`, `dataclasses`, `hashlib`, `json`, `math`, `http.server`, `argparse`, `tracemalloc`, `threading`, `unittest`).
- **Third-Party Packages**: None (`dependencies = []` in `pyproject.toml`).
- **Storage**: Embedded SQLite 3 database initialized with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`.

## 2. Domain Data Contracts

### 2.1 CellReading (`cellhouse_slice`)
- `reading_id: str` — Unique sensor sample identifier.
- `cell_bank: str` — Electrolytic cell bank code (for example `BANK-A`).
- `cathode_slot: int` — Starter-sheet hanger slot index (`>= 0`).
- `harvest_ts: float` — Harvest cycle timestamp in seconds.
- `current_density: float` — Applied current density (A/m2).
- `cu_conc_gl: float` — Electrolyte Cu2+ concentration (g/L).
- `h2so4_conc_gl: float` — Electrolyte H2SO4 concentration (g/L).
- `additive_ratio: float` — Glue-to-thiourea dosing ratio.
- `cell_voltage_mv: float` — Measured cell terminal voltage (mV).
- `peel_rate: float` — Observed cathode nodule peel-rate target.
- `is_padding: bool` — Frame padding indicator (`True` rows are excluded).
- `cell_online: bool` — Active cell indicator (`False` rows are excluded).
- `dosing_version: str` — Active electrolyte additive recipe tag.

### 2.2 Numerical Invariants
1. **Six-Mode Equivalence**: `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` runs over the same cohort MUST yield `max_grad_abs_diff == 0` and `max_weight_abs_diff == 0`.
2. **Offset Shift Invariance**: Adding a constant shift `+1e9` to telemetry channels MUST preserve normalized feature values and scale statistics without cancellation loss.
3. **Zero-Variance and Empty-Bank Safety**: Constant channels MUST return normalized `0` without division errors; empty banks MUST return a valid fallback profile.
4. **Causal Cutoff Isolation**: Readings with `harvest_ts > cutoff_ts` MUST be rejected before normalization and reduction.
5. **Extreme Score Stability**: Bank severity scores spanning `[-1000, +1000]` MUST yield finite normalized weights summing to `1.0` without overflow or underflow, invariant to constant shifts.
6. **Exact Retraction**: Subtracting a retracted cell's `RetractionDelta` from `ReducedBatchStats` MUST match full recomputation without that cell (`grad_digest` identical).
7. **Atomic Rollback Fencing**: Rolling back from epoch `E` to `T < E` MUST increment `fencing_token`, purge uncommitted staged gradients, restore normalization/weights/drift state to `T`, and reject subsequent writes presenting stale tokens.
8. **Tank-Cycle Reconciliation Parity**: For a `CycleSpec`, chunked, shuffled, sharded, and restart-resumed uploads covering the same canonical `(cell_bank, cathode_slot, reading_id)` set MUST produce identical per-cell `peel_rate` strings and `CyclePeelReport.report_digest` as the one-shot whole-cycle report. Replaying an existing `upload_key` MUST return `replayed=true` with zero newly applied observations.
9. **Cohort Isolation**: Settled per-cell peel rates MUST equal the cell's isolated (same canonical set) result. A `CohortGroup` MUST only contain cells sharing `(cell_class, dosing_version, current_band)`; `legacy` high-current cells and `new` cells MUST NOT share a group. Every `GroupingDecision` MUST carry deterministic `BasisFactor` evidence and a rationale, persisted with the settlement.
10. **Cycle Publish Gate**: A cycle whose declared expected slots are not all covered MUST NOT write a settlement; its ledger view MUST return the latest prior settled `tank_cell_last_results` row with `source="previous_cycle"` (or `source="none"` for the first cycle). Only a complete `finalize` atomically publishes the new report and switches the ledger source to `current_cycle`.
11. **Cycle Audit Isolation**: `is_padding`/`cell_online=false` frames, declared `empty_slots`, and readings with `harvest_ts < window_start_ts` (`overdue_sample`) MUST be excluded from the peel denominator and recorded as audit events; NaN/sentinel/future rows retain the `cellhouse_slice` rejection reasons.

### 2.3 Tank-Cycle Contracts (`tank_cycle_reconcile`)
- `CycleSpec(cycle_id, window_start_ts, window_end_ts, cells: tuple[CellCycleSpec], dosing_version, collect_deadline_ts=None, note="")`.
- `CellCycleSpec(cell_id, cell_class ∈ {new, standard, legacy}, expected_slots: tuple[int], empty_slots: tuple[int], current_band=None, dosing_version=None)`; `cell_id` defaults to the reading's `cell_bank`; optional raw payload fields `cell_id`, `cell_class`/`generation`, `cell_age_days`, `current_band` are accepted.
- Peel aggregation is slot-balanced exact Decimal: slot mean over canonical observations → mean of slot means per cell; published `peel_rate` quantized to `1e-6` with `ROUND_HALF_EVEN`; `peel_rate_full` at `1e-12`; sums at `1e-18` in Decimal context prec=32.
- `CohortPolicy(merge_load_threshold=0.80, current_band_width=20, legacy_current_min=330, new_current_max=275, max_group_size=12)`. Load `l ∈ [0,1]` is explicit or `min(1, pending_count / compute_capacity)`; `l < threshold` yields one independent singleton group per cell.
- `CycleUploadReceipt` is keyed by idempotent `upload_key` and records `applied_count`, `duplicate_cycle_count`, sorted audit `rejected`, `total_observations`, `completeness`, and `revision`.
- `CycleSettlement(settled, status, complete, missing, report: CyclePeelReport|None, decision: GroupingDecision|None, ledger_peel, message)`; incomplete non-strict finalization returns `settled=false` with the previous ledger view; `strict=true` raises `CycleIncompleteError`.

## 3. SQLite Schema (`tank_epoch_ledger`)

- `ledger_head(singleton_id, active_epoch_id, fencing_token, next_epoch_seq)`
- `tank_epochs(epoch_id, parent_epoch_id, fencing_token, dosing_version, weights_json, norm_json, drift_json, status, created_at)`
- `cathode_batches(batch_key, epoch_id, payload_hash, active_count, grad_digest, status, created_at)`
- `retracted_cells(retraction_id, batch_key, reading_key, epoch_id, reason, created_at)`

Cycle reconciliation adds four tables in the same WAL database:

- `tank_cycle_specs(cycle_id PRIMARY KEY, spec_json, status, created_at, updated_at, published_report_json, decision_json, report_digest)`
- `tank_cycle_uploads(upload_key PRIMARY KEY, cycle_id, batch_key, chunk_seq, payload_json, receipt_json, applied_at)`
- `tank_cycle_settlements(cycle_id, settled_at, report_json, decision_json, digest, PRIMARY KEY(cycle_id, settled_at))`
- `tank_cell_last_results(cell_id, cycle_id, peel_rate, report_json, settled_at, PRIMARY KEY(cell_id, cycle_id))`

All write transitions execute inside explicit `BEGIN IMMEDIATE` transactions.

## 4. CLI and HTTP Interface Specification

### 4.1 CLI (`python3 -m cathode_copper_accum`)
- `demo [--db-path PATH]` — Runs a two-epoch tankhouse cycle and six-mode parity verification; prints JSON summary.
- `bench [--items N] [--batches B] [--seed S]` — Benchmarks streaming throughput, P95 latency (ms), and `tracemalloc` peak memory (KiB).
- `fault-replay [--db-path PATH]` — Executes six-mode parity, idempotency, payload conflict, retraction, and cross-module fenced rollback checks.
- `cycle-demo [--db-path PATH] [--seed S]` — Replays the night-shift restart narrative (resume parity, concurrent mixed posting, publish gate, cohort basis); exits `0` iff every named check passes.
- `serve [--host HOST] [--port PORT] [--db-path PATH]` — Starts `ThreadingHTTPServer`.

### 4.2 HTTP Status Codes
- `200 OK`: Successful health, route listing, commit (including idempotent replay), ledger query, rollback, or parity audit; cycle register/upload/status/plan/finalize (including a non-strict incomplete finalize with `settled=false`); cycle narrative parity.
- `400 Bad Request`: Missing required JSON fields or invalid numeric types.
- `404 Not Found`: Unknown HTTP method or path, or unknown `cycle_id`.
- `409 Conflict`: `BatchKeyConflictError`, `EpochConflictError`, `EpochFenceError`, `DosingFenceError`, `CycleConflictError`, or strict `CycleIncompleteError`.

### 4.3 Tank-Cycle HTTP Routes
- `POST /api/v1/cycles/register` — body `CycleSpec` JSON; idempotent for identical specs, `409` on mismatch.
- `POST /api/v1/cycles/upload` — body `{cycle_id, upload_key, batch_key?, chunk_seq?, readings[]}`; returns `CycleUploadReceipt`.
- `GET /api/v1/cycles/{cycle_id}` — returns `CycleStatus` (staging results, `ledger_peel` last-result view, receipts, audit counts).
- `POST /api/v1/cycles/plan` — body `{cycle_id, load_factor? | pending_count?, compute_capacity?}`; returns `GroupingDecision`.
- `POST /api/v1/cycles/{cycle_id}/finalize` — body `{load_factor?, pending_count?, compute_capacity?, strict?}`; returns `CycleSettlement`.
- `POST /api/v1/cycles/parity` — optional `{seed}`; returns `run_narrative_scenario` report with per-check pass flags.

## 5. Phase-2 Extension Contracts

- **Site-Scoped Keys**: Phase-2 multi-refinery deployment may extend canonical keys with a `site_id` prefix while preserving lexical ordering and SHA-256 payload digests.
- **Persistent Retraction Replay**: Phase-2 automated backfill may trigger epoch rollback and deterministic re-commit of non-retracted readings directly from `retracted_cells` audit entries.
