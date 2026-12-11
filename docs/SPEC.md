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

## 3. SQLite Schema (`tank_epoch_ledger`)

- `ledger_head(singleton_id, active_epoch_id, fencing_token, next_epoch_seq)`
- `tank_epochs(epoch_id, parent_epoch_id, fencing_token, dosing_version, weights_json, norm_json, drift_json, status, created_at)`
- `cathode_batches(batch_key, epoch_id, payload_hash, active_count, grad_digest, status, created_at)`
- `retracted_cells(retraction_id, batch_key, reading_key, epoch_id, reason, created_at)`

All write transitions execute inside explicit `BEGIN IMMEDIATE` transactions.

## 4. CLI and HTTP Interface Specification

### 4.1 CLI (`python3 -m cathode_copper_accum`)
- `demo [--db-path PATH]` — Runs a two-epoch tankhouse cycle and six-mode parity verification; prints JSON summary.
- `bench [--items N] [--batches B] [--seed S]` — Benchmarks streaming throughput, P95 latency (ms), and `tracemalloc` peak memory (KiB).
- `fault-replay [--db-path PATH]` — Executes six-mode parity, idempotency, payload conflict, retraction, and cross-module fenced rollback checks.
- `serve [--host HOST] [--port PORT] [--db-path PATH]` — Starts `ThreadingHTTPServer`.

### 4.2 HTTP Status Codes
- `200 OK`: Successful health, route listing, commit (including idempotent replay), ledger query, rollback, or parity audit.
- `400 Bad Request`: Missing required JSON fields or invalid numeric types.
- `404 Not Found`: Unknown HTTP method or path.
- `409 Conflict`: `BatchKeyConflictError`, `EpochConflictError`, `EpochFenceError`, or `DosingFenceError`.

## 5. Phase-2 Extension Contracts

- **Site-Scoped Keys**: Phase-2 multi-refinery deployment may extend canonical keys with a `site_id` prefix while preserving lexical ordering and SHA-256 payload digests.
- **Persistent Retraction Replay**: Phase-2 automated backfill may trigger epoch rollback and deterministic re-commit of non-retracted readings directly from `retracted_cells` audit entries.
