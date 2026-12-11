"""SQLite WAL tankhouse epoch ledger with BEGIN IMMEDIATE concurrency control."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .contracts import (
    BatchKeyConflictError,
    BatchLedgerEntry,
    CommitLedgerReceipt,
    EpochConflictError,
    EpochRecord,
    LedgerStateSummary,
    RetractionRecord,
    RollbackLedgerResult,
)

_DDL_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_head ("
    "singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), "
    "active_epoch_id INTEGER NOT NULL, fencing_token INTEGER NOT NULL, next_epoch_seq INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS tank_epochs ("
    "epoch_id INTEGER PRIMARY KEY, parent_epoch_id INTEGER, fencing_token INTEGER NOT NULL, "
    "dosing_version TEXT NOT NULL, weights_json TEXT NOT NULL, norm_json TEXT NOT NULL, "
    "drift_json TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cathode_batches ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, grad_digest TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_cells ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
    "reading_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, reason TEXT NOT NULL, "
    "created_at REAL NOT NULL, UNIQUE(batch_key, reading_key))",
)


class TankEpochLedgerService:
    """Manages atomic epoch checkpoints, idempotent batch commits, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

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

    def _init_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            with self._immediate_tx():
                for stmt in _DDL_STATEMENTS:
                    self._conn.execute(stmt)
            return str(mode_row[0]) if mode_row else "unknown"

    def ensure_genesis_epoch(
        self, dosing_version: str, weights_json: str, norm_json: str, drift_json: str
    ) -> EpochRecord:
        """Idempotently initialize epoch 0 if the ledger is empty."""
        with self._immediate_tx():
            if self._conn.execute("SELECT 1 FROM ledger_head WHERE singleton_id = 1").fetchone() is None:
                self._conn.execute(
                    "INSERT INTO tank_epochs VALUES (0, NULL, 0, ?, ?, ?, ?, 'active', ?)",
                    (dosing_version, weights_json, norm_json, drift_json, time.time()),
                )
                self._conn.execute("INSERT INTO ledger_head VALUES (1, 0, 0, 1)")
            return self._row_to_epoch(
                self._conn.execute("SELECT * FROM tank_epochs WHERE epoch_id = 0").fetchone()
            )

    def get_head(self) -> tuple[int, int]:
        """Return current (active_epoch_id, fencing_token)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT active_epoch_id, fencing_token FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            return (0, 0) if row is None else (int(row[0]), int(row[1]))

    def check_batch_idempotency(self, batch_key: str, payload_hash: str) -> CommitLedgerReceipt | None:
        """Return existing receipt on idempotent replay or raise on payload conflict."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None or str(row["status"]) == "rolled_back":
                return None
            if str(row["payload_hash"]) != payload_hash:
                raise BatchKeyConflictError(f"batch_key {batch_key!r} payload_hash mismatch")
            return CommitLedgerReceipt(
                batch_key, int(row["epoch_id"]), self.get_head()[1], True,
                str(row["payload_hash"]), str(row["grad_digest"]),
            )

    def commit_batch_epoch(
        self, batch_key: str, payload_hash: str, active_count: int, grad_digest: str,
        expected_epoch_id: int, expected_fencing_token: int, dosing_version: str,
        weights_json: str, norm_json: str, drift_json: str,
    ) -> CommitLedgerReceipt:
        """Atomically persist a batch and its new epoch checkpoint under BEGIN IMMEDIATE."""
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM cathode_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None and str(existing["status"]) != "rolled_back":
                if str(existing["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(f"batch_key {batch_key!r} conflict: payload hash mismatch")
                return CommitLedgerReceipt(
                    batch_key, int(existing["epoch_id"]), self.get_head()[1], True,
                    str(existing["payload_hash"]), str(existing["grad_digest"]),
                )

            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token, next_epoch_seq FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            cur_ep, cur_tok, next_ep = int(head[0]), int(head[1]), int(head[2])
            if cur_ep != expected_epoch_id or cur_tok != expected_fencing_token:
                raise EpochConflictError(
                    f"concurrency mismatch: ({expected_epoch_id}, {expected_fencing_token}) != ({cur_ep}, {cur_tok})"
                )

            now = time.time()
            self._conn.execute(
                "INSERT INTO tank_epochs VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)",
                (next_ep, cur_ep, cur_tok, dosing_version, weights_json, norm_json, drift_json, now),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO cathode_batches VALUES (?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, next_ep, payload_hash, active_count, grad_digest, now),
            )
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, next_epoch_seq = ? WHERE singleton_id = 1",
                (next_ep, next_ep + 1),
            )
            return CommitLedgerReceipt(batch_key, next_ep, cur_tok, False, payload_hash, grad_digest)

    def record_retraction(
        self, batch_key: str, reading_key: str, epoch_id: int, reason: str
    ) -> RetractionRecord:
        """Idempotently persist a late-cell retraction audit record."""
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM retracted_cells WHERE batch_key = ? AND reading_key = ?",
                (batch_key, reading_key),
            ).fetchone()
            if existing is not None:
                return RetractionRecord(
                    int(existing[0]), str(existing[1]), str(existing[2]),
                    int(existing[3]), str(existing[4]), float(existing[5]), True,
                )
            now = time.time()
            cur = self._conn.execute(
                "INSERT INTO retracted_cells (batch_key, reading_key, epoch_id, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (batch_key, reading_key, epoch_id, reason, now),
            )
            return RetractionRecord(int(cur.lastrowid or 0), batch_key, reading_key, epoch_id, reason, now, False)

    def rollback_to_epoch(
        self, target_epoch_id: int, reason: str = "operator_rollback"
    ) -> RollbackLedgerResult:
        """Roll back ledger head to target_epoch_id and increment fencing_token."""
        with self._immediate_tx():
            head = self._conn.execute(
                "SELECT active_epoch_id, fencing_token FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise EpochConflictError("ledger genesis epoch not initialized")
            prev_ep, new_tok = int(head[0]), int(head[1]) + 1
            target = self._conn.execute(
                "SELECT * FROM tank_epochs WHERE epoch_id = ? AND status = 'active'", (target_epoch_id,)
            ).fetchone()
            if target is None or target_epoch_id > prev_ep:
                raise EpochConflictError(f"target epoch {target_epoch_id} unavailable from {prev_ep}")

            ep_cnt = self._conn.execute(
                "UPDATE tank_epochs SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'active'",
                (target_epoch_id,),
            ).rowcount
            bt_cnt = self._conn.execute(
                "UPDATE cathode_batches SET status = 'rolled_back' WHERE epoch_id > ? AND status = 'committed'",
                (target_epoch_id,),
            ).rowcount
            self._conn.execute(
                "UPDATE ledger_head SET active_epoch_id = ?, fencing_token = ? WHERE singleton_id = 1",
                (target_epoch_id, new_tok),
            )
            return RollbackLedgerResult(self._row_to_epoch(target), prev_ep, new_tok, ep_cnt, bt_cnt, reason)

    def get_epoch(self, epoch_id: int) -> EpochRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tank_epochs WHERE epoch_id = ?", (epoch_id,)).fetchone()
            return None if row is None else self._row_to_epoch(row)

    def summarize(self, recent_limit: int = 10) -> LedgerStateSummary:
        """Return summary statistics and recent batch records."""
        with self._lock:
            active_ep, token = self.get_head()
            committed = int(self._conn.execute("SELECT COUNT(*) FROM cathode_batches WHERE status = 'committed'").fetchone()[0])
            rolled = int(self._conn.execute("SELECT COUNT(*) FROM tank_epochs WHERE status = 'rolled_back'").fetchone()[0])
            retracted = int(self._conn.execute("SELECT COUNT(*) FROM retracted_cells").fetchone()[0])
            rows = self._conn.execute(
                "SELECT * FROM cathode_batches ORDER BY created_at DESC LIMIT ?", (recent_limit,)
            ).fetchall()
            recent = tuple(
                BatchLedgerEntry(str(r[0]), int(r[1]), str(r[2]), int(r[3]), str(r[4]), str(r[5]), float(r[6]))
                for r in rows
            )
            return LedgerStateSummary(active_ep, token, self._journal_mode, committed, rolled, retracted, recent)

    @staticmethod
    def _row_to_epoch(row: sqlite3.Row) -> EpochRecord:
        return EpochRecord(
            int(row[0]), None if row[1] is None else int(row[1]), int(row[2]),
            str(row[3]), str(row[4]), str(row[5]), str(row[6]), str(row[7]), float(row[8]),
        )
