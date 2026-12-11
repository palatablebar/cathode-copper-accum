> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cathode-copper-accum

Deterministic micro-batch gradient accumulation and permutation-invariant reduction service for electrolytic copper starter-sheet cathode nodule peel-rate modeling. Built strictly on the Python 3.11 standard library with SQLite WAL persistence.

## Local Python Quickstart

Run the full unit test suite and CLI workflows directly with Python 3.11 (no third-party dependencies required):

```bash
# Run all unit tests via stdlib unittest
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Or via pytest if installed in your environment
PYTHONPATH=src pytest -q

# Execute a two-epoch tankhouse demo with parity verification
PYTHONPATH=src python3 -m cathode_copper_accum demo

# Run streaming memory and latency benchmark
PYTHONPATH=src python3 -m cathode_copper_accum bench --items 1200 --batches 12

# Run six-mode parity, idempotency, retraction, and fenced rollback replay
PYTHONPATH=src python3 -m cathode_copper_accum fault-replay

# Start the local HTTP API server
PYTHONPATH=src python3 -m cathode_copper_accum serve --host 127.0.0.1 --port 8000
```

## Domain Overview and Architecture

In copper electrorefining tankhouses, starter-sheet cathode nodule growth and peel-rate anomalies depend on cell current density (A/m2), electrolyte Cu2+ and H2SO4 concentration, glue/thiourea additive dosing ratio, and cell voltage (mV). Telemetry arrives from multiple electrolytic cell banks in asynchronous micro-batches, out-of-order shards, or padded PLC frames containing offline cells and late assay retractions.

`cathode_copper_accum` organizes the processing pipeline into seven physically isolated subpackages arranged as a strict DAG:

| Subpackage | Responsibility |
| --- | --- |
| `cellhouse_slice` | Telemetry intake, causal harvest-cycle cutoff, offline/padding mask and non-finite sentinel rejection, canonical key sorting, and deterministic sharding. |
| `nodule_feature_norm` | IQR-midpoint anchored offset-invariant feature normalization with high-precision fixed decimal arithmetic, zero-variance protection, and empty-bank guards. |
| `cathode_tree_sum` | Balanced pairwise binary-tree fixed-precision reduction over canonical `(cell_bank, cathode_slot, reading_id)` keys and exact late-cell retraction deltas. |
| `plating_grad_accum` | RMS-damped micro-batch gradient accumulator with L2 norm clipping, cycle-decay step schedule, epoch/token fencing, and atomic staged-gradient purge on rollback. |
| `dendrite_drift_gate` | Cross-batch dendrite short-circuit drift monitor, max-shifted exponential cell-bank weighting, anomalous tank quarantine, and dosing-version fencing. |
| `tank_epoch_ledger` | SQLite WAL ledger (`tank_epochs`, `cathode_batches`, `retracted_cells`) with `BEGIN IMMEDIATE` optimistic epoch concurrency, idempotent batch keys, and rollback. |
| `copper_parity_probe` | Six-mode parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback/retraction fault-replay runner, and `tracemalloc` benchmark probe. |

## HTTP API and Configuration

Default parameters live in `config/defaults.json` and can be overridden via CLI arguments or `TANKHOUSE_DB_PATH`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Service liveness and current SQLite WAL ledger head (`active_epoch_id`, `fencing_token`). |
| `GET` | `/routes` | JSON catalog of all registered routes. |
| `POST` | `/api/v1/cells/commit` | Commit a tankhouse telemetry batch with idempotent `batch_key` and optimistic epoch concurrency. |
| `GET` | `/api/v1/cells/ledger` | Inspect ledger head, active peel-rate weights, quarantined banks, and recent batch records. |
| `POST` | `/api/v1/cells/rollback` | Atomically roll back to a prior epoch, increment the fencing token, and restore downstream state. |
| `POST` | `/api/v1/cells/parity` | Execute six-mode equivalence verification against supplied or synthetic tankhouse cohorts. |

## Phase-2 Roadmap

Planned Phase-2 extensions documented in `docs/DESIGN.md` and `docs/SPEC.md` include:

- Cross-tankhouse federated gradient aggregation across geographically separate refinery sites.
- Streaming OPC-UA / Modbus PLC ingestion adapter feeding `cellhouse_slice` directly.
- Non-linear interaction terms between electrolyte temperature, additive aging, and nodule peel rate.

## Optional Container Deployment

To run the HTTP API inside a container bound to host port `18575`:

```bash
docker compose up -d --build
curl http://127.0.0.1:18575/healthz
docker compose down
```
