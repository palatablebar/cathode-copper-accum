"""Unit tests for tank_epoch_ledger SQLite WAL persistence, concurrency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cathode_copper_accum.tank_epoch_ledger import (
    BatchKeyConflictError,
    EpochConflictError,
    TankEpochLedgerService,
)


class TestTankEpochLedgerService(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "tank_ledger.sqlite3"
        self.ledger = TankEpochLedgerService(self.db_path)
        self.ledger.ensure_genesis_epoch("dose-v1.0", '{"b":0}', '{"n":0}', '{"d":0}')

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_wal_journal_mode_enabled_on_file_database(self) -> None:
        self.assertEqual(self.ledger.journal_mode.lower(), "wal")
        self.assertEqual(self.ledger.get_head(), (0, 0))

    def test_idempotent_batch_key_replay_and_payload_conflict_rejection(self) -> None:
        rec1 = self.ledger.commit_batch_epoch(
            "bk-001", "hash-a", 12, "dig-1", 0, 0, "dose-v1.0", '{"w":1}', '{"n":1}', '{"d":1}'
        )
        self.assertFalse(rec1.replayed)
        self.assertEqual(rec1.epoch_id, 1)

        rec_replay = self.ledger.commit_batch_epoch(
            "bk-001", "hash-a", 12, "dig-1", 1, 0, "dose-v1.0", '{"w":1}', '{"n":1}', '{"d":1}'
        )
        self.assertTrue(rec_replay.replayed)
        self.assertEqual(rec_replay.epoch_id, 1)

        with self.assertRaises(BatchKeyConflictError):
            self.ledger.commit_batch_epoch(
                "bk-001", "hash-different", 12, "dig-x", 1, 0, "dose-v1.0", "{}", "{}", "{}"
            )

    def test_optimistic_epoch_and_token_concurrency_conflict(self) -> None:
        self.ledger.commit_batch_epoch(
            "bk-001", "hash-1", 10, "dig-1", 0, 0, "dose-v1.0", "{}", "{}", "{}"
        )
        with self.assertRaises(EpochConflictError):
            self.ledger.commit_batch_epoch(
                "bk-002", "hash-2", 10, "dig-2", 0, 0, "dose-v1.0", "{}", "{}", "{}"
            )
        with self.assertRaises(EpochConflictError):
            self.ledger.commit_batch_epoch(
                "bk-002", "hash-2", 10, "dig-2", 1, 99, "dose-v1.0", "{}", "{}", "{}"
            )

    def test_rollback_marks_future_epochs_and_increments_fencing_token(self) -> None:
        self.ledger.commit_batch_epoch(
            "bk-001", "h1", 8, "d1", 0, 0, "dose-v1.0", '{"w":1}', '{"n":1}', '{"d":1}'
        )
        self.ledger.commit_batch_epoch(
            "bk-002", "h2", 8, "d2", 1, 0, "dose-v1.0", '{"w":2}', '{"n":2}', '{"d":2}'
        )
        rb = self.ledger.rollback_to_epoch(1, reason="bad_batch_2")
        self.assertEqual(rb.restored_epoch.epoch_id, 1)
        self.assertEqual(rb.restored_epoch.weights_json, '{"w":1}')
        self.assertEqual(rb.new_fencing_token, 1)
        self.assertEqual(rb.rolled_back_epochs, 1)
        self.assertEqual(rb.rolled_back_batches, 1)
        self.assertEqual(self.ledger.get_head(), (1, 1))

        # Subsequent commit with stale token 0 must fail
        with self.assertRaises(EpochConflictError):
            self.ledger.commit_batch_epoch("bk-003", "h3", 8, "d3", 1, 0, "dose-v1.0", "{}", "{}", "{}")

        # Commit with new fencing token 1 succeeds and gets monotonic epoch_id 3
        rec3 = self.ledger.commit_batch_epoch("bk-003", "h3", 8, "d3", 1, 1, "dose-v1.0", "{}", "{}", "{}")
        self.assertEqual(rec3.epoch_id, 3)

    def test_late_cell_retraction_is_idempotent(self) -> None:
        r1 = self.ledger.record_retraction("bk-001", "BANK-A:2:R01", 1, "assay_recheck")
        r2 = self.ledger.record_retraction("bk-001", "BANK-A:2:R01", 1, "assay_recheck")
        self.assertFalse(r1.already_retracted)
        self.assertTrue(r2.already_retracted)
        self.assertEqual(r1.retraction_id, r2.retraction_id)

    def test_summary_and_invalid_rollback_target(self) -> None:
        self.ledger.commit_batch_epoch("bk-001", "h1", 5, "d1", 0, 0, "dose-v1.0", "{}", "{}", "{}")
        summary = self.ledger.summarize(recent_limit=5)
        self.assertEqual(summary.active_epoch_id, 1)
        self.assertEqual(summary.committed_batches, 1)
        with self.assertRaises(EpochConflictError):
            self.ledger.rollback_to_epoch(99)


if __name__ == "__main__":
    unittest.main()
