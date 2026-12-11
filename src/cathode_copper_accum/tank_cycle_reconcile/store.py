"""SQLite WAL persistence for tank-cycle sessions, uploads, and settlements.

The store is deliberately self-contained (its own connection to the same WAL
database file the epoch ledger uses).  It provides:

* ``tank_cycle_specs`` — cycle specification plus the *published* settlement for
  the current cycle (the only values the books may show once a cycle settles);
* ``tank_cycle_uploads`` — every idempotent upload envelope (raw observations +
  receipt), so a night-shift restart can rebuild the canonical session exactly;
* ``tank_cycle_settlements`` — append-only settlement/decision history;
* ``tank_cell_last_results`` — the last settled peel result per cell across
  cycles, which is what the ledger keeps serving while a new cycle is incomplete
  ("槽次未收齐前，账上仍用上次结果").

All writes run inside ``BEGIN IMMEDIATE`` and are guarded by a process lock;
connections are opened ``check_same_thread=False`` so worker threads may post
concurrently.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .contracts import CycleConflictError

_DDL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS tank_cycle_specs ("
    "cycle_id TEXT PRIMARY KEY, spec_json TEXT NOT NULL, status TEXT NOT NULL, "
    "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
    "published_report_json TEXT, decision_json TEXT, report_digest TEXT)",
    "CREATE TABLE IF NOT EXISTS tank_cycle_uploads ("
    "upload_key TEXT PRIMARY KEY, cycle_id TEXT NOT NULL, batch_key TEXT NOT NULL, "
    "chunk_seq INTEGER NOT NULL, payload_json TEXT NOT NULL, receipt_json TEXT NOT NULL, "
    "applied_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS tank_cycle_settlements ("
    "cycle_id TEXT NOT NULL, settled_at REAL NOT NULL, report_json TEXT NOT NULL, "
    "decision_json TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY (cycle_id, settled_at))",
    "CREATE TABLE IF NOT EXISTS tank_cell_last_results ("
    "cell_id TEXT NOT NULL, cycle_id TEXT NOT NULL, peel_rate TEXT NOT NULL, "
    "report_json TEXT NOT NULL, settled_at REAL NOT NULL, PRIMARY KEY (cell_id, cycle_id))",
    "CREATE INDEX IF NOT EXISTS idx_tank_cycle_uploads_cycle ON tank_cycle_uploads(cycle_id, chunk_seq)",
    "CREATE INDEX IF NOT EXISTS idx_tank_cell_last_cell ON tank_cell_last_results(cell_id, settled_at)",
)


class CycleSessionStore:
    """Thread-safe SQLite-backed cycle upload/settlement store."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_path, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            with self._immediate_tx():
                for stmt in _DDL:
                    self._conn.execute(stmt)

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    # ---- cycle specs -------------------------------------------------------

    def upsert_spec(self, cycle_id: str, spec_json: str, status: str = "collecting") -> dict[str, Any]:
        """Insert a cycle spec; re-registering an identical spec is idempotent."""
        now = time.time()
        with self._immediate_tx():
            row = self._conn.execute(
                "SELECT spec_json, status FROM tank_cycle_specs WHERE cycle_id = ?",
                (cycle_id,),
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO tank_cycle_specs (cycle_id, spec_json, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (cycle_id, spec_json, status, now, now),
                )
                return {"cycle_id": cycle_id, "spec_json": spec_json, "status": status, "created": True}
            if str(row["spec_json"]) != spec_json:
                raise CycleConflictError(
                    f"cycle {cycle_id!r} already registered with a different specification"
                )
            return {
                "cycle_id": cycle_id,
                "spec_json": str(row["spec_json"]),
                "status": str(row["status"]),
                "created": False,
            }

    def get_spec_row(self, cycle_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tank_cycle_specs WHERE cycle_id = ?", (cycle_id,)
            ).fetchone()
            return None if row is None else dict(row)

    # ---- uploads -----------------------------------------------------------

    def insert_upload(
        self,
        upload_key: str,
        cycle_id: str,
        batch_key: str,
        chunk_seq: int,
        payload_json: str,
        receipt_json: str,
    ) -> bool:
        """Persist an upload envelope. Return False when upload_key is a replay."""
        now = time.time()
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT receipt_json FROM tank_cycle_uploads WHERE upload_key = ?",
                (upload_key,),
            ).fetchone()
            if existing is not None:
                return False
            self._conn.execute(
                "INSERT INTO tank_cycle_uploads "
                "(upload_key, cycle_id, batch_key, chunk_seq, payload_json, receipt_json, applied_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (upload_key, cycle_id, batch_key, int(chunk_seq), payload_json, receipt_json, now),
            )
            return True

    def get_upload(self, upload_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tank_cycle_uploads WHERE upload_key = ?", (upload_key,)
            ).fetchone()
            return None if row is None else dict(row)

    def list_uploads(self, cycle_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tank_cycle_uploads WHERE cycle_id = ? "
                "ORDER BY chunk_seq ASC, applied_at ASC, upload_key ASC",
                (cycle_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    # ---- settlement --------------------------------------------------------

    def save_settlement(
        self,
        cycle_id: str,
        report_json: str,
        decision_json: str,
        digest: str,
        cell_results: Sequence[Mapping[str, Any]],
    ) -> float:
        """Atomically persist settlement, published report, and per-cell last results."""
        settled_at = time.time()
        with self._immediate_tx():
            self._conn.execute(
                "INSERT INTO tank_cycle_settlements (cycle_id, settled_at, report_json, decision_json, digest) "
                "VALUES (?, ?, ?, ?, ?)",
                (cycle_id, settled_at, report_json, decision_json, digest),
            )
            self._conn.execute(
                "UPDATE tank_cycle_specs SET status = 'settled', updated_at = ?, "
                "published_report_json = ?, decision_json = ?, report_digest = ? "
                "WHERE cycle_id = ?",
                (settled_at, report_json, decision_json, digest, cycle_id),
            )
            for cell in cell_results:
                self._conn.execute(
                    "INSERT INTO tank_cell_last_results "
                    "(cell_id, cycle_id, peel_rate, report_json, settled_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(cell_id, cycle_id) DO UPDATE SET "
                    "peel_rate = excluded.peel_rate, report_json = excluded.report_json, "
                    "settled_at = excluded.settled_at",
                    (
                        str(cell["cell_id"]),
                        cycle_id,
                        str(cell["peel_rate"]),
                        json.dumps(cell, sort_keys=True, ensure_ascii=False),
                        settled_at,
                    ),
                )
            return settled_at

    def latest_cell_result(self, cell_id: str, exclude_cycle_id: str | None = None) -> dict[str, Any] | None:
        """Return the most recent settled result for a cell (the 'last book value')."""
        with self._lock:
            if exclude_cycle_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM tank_cell_last_results WHERE cell_id = ? AND cycle_id != ? "
                    "ORDER BY settled_at DESC LIMIT 1",
                    (cell_id, exclude_cycle_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM tank_cell_last_results WHERE cell_id = ? "
                    "ORDER BY settled_at DESC LIMIT 1",
                    (cell_id,),
                ).fetchone()
            return None if row is None else dict(row)

    def latest_cell_results(self, cell_ids: Sequence[str], exclude_cycle_id: str | None = None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for cell_id in cell_ids:
            row = self.latest_cell_result(str(cell_id), exclude_cycle_id)
            if row is not None:
                out[str(cell_id)] = row
        return out

    def list_settlements(self, cycle_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT cycle_id, settled_at, digest FROM tank_cycle_settlements "
                "WHERE cycle_id = ? ORDER BY settled_at ASC",
                (cycle_id,),
            ).fetchall()
            return [dict(row) for row in rows]
