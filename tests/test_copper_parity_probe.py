"""Unit tests for copper_parity_probe six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cathode_copper_accum.copper_parity_probe import (
    CopperParityProbeService,
    generate_tankhouse_cohort,
)
from cathode_copper_accum.plating_grad_accum import PeelRateWeights


class TestCopperParityProbeService(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = CopperParityProbeService()

    def test_six_mode_parity_exact_zero_divergence(self) -> None:
        cohort = generate_tankhouse_cohort(count=24, seed=1506)
        report = self.probe.verify_six_mode_parity(readings=cohort, seed=1506)
        self.assertTrue(report.all_equivalent)
        self.assertEqual(report.max_grad_abs_diff, "0")
        self.assertEqual(report.max_weight_abs_diff, "0")
        modes = {snap.mode for snap in report.modes}
        self.assertEqual(modes, {"full", "single", "micro", "shuffled", "sharded", "padded"})

    def test_six_mode_parity_with_non_zero_initial_weights(self) -> None:
        from decimal import Decimal

        params = PeelRateWeights(
            bias=Decimal("0.12"),
            weights=(Decimal("0.05"), Decimal("-0.04"), Decimal("0.02"), Decimal("-0.07"), Decimal("0.09")),
        )
        cohort = generate_tankhouse_cohort(count=18, seed=2026)
        report = self.probe.verify_six_mode_parity(readings=cohort, initial_params=params, seed=2026)
        self.assertTrue(report.all_equivalent)
        self.assertEqual(report.max_weight_abs_diff, "0")

    def test_fault_replay_passes_all_invariants_with_file_wal_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fault.sqlite3"
            report = self.probe.run_fault_replay(db_path=db_path)
            self.assertTrue(report.all_passed)
            self.assertTrue(report.six_mode_parity_ok)
            self.assertTrue(report.idempotent_replay_ok)
            self.assertTrue(report.payload_conflict_rejected)
            self.assertTrue(report.retraction_exact_match)
            self.assertTrue(report.stale_grad_fence_rejected)
            self.assertTrue(report.stale_drift_fence_rejected)
            self.assertTrue(report.stale_ledger_fence_rejected)
            self.assertTrue(report.quarantine_cleared_on_rollback)
            self.assertEqual(report.rollback_restored_epoch, 1)

    def test_memory_benchmark_reports_bounded_tracemalloc_peak(self) -> None:
        report = self.probe.run_memory_benchmark(items=240, batches=6, seed=1506)
        self.assertEqual(report.items, 240)
        self.assertEqual(report.batches, 6)
        self.assertTrue(report.linear_bound_ok)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)

    def test_cohort_generator_deterministic_and_supports_voltage_spike(self) -> None:
        a = generate_tankhouse_cohort(count=9, seed=77)
        b = generate_tankhouse_cohort(count=9, seed=77)
        self.assertEqual(a, b)
        spiked = generate_tankhouse_cohort(
            count=9, seed=77, voltage_offset_bank="BANK-B", voltage_spike_mv=120.0
        )
        bank_b_a = [r.cell_voltage_mv for r in a if r.cell_bank == "BANK-B"]
        bank_b_s = [r.cell_voltage_mv for r in spiked if r.cell_bank == "BANK-B"]
        self.assertTrue(all(s > v + 100.0 for v, s in zip(bank_b_a, bank_b_s)))

    def test_benchmark_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_memory_benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            self.probe.run_memory_benchmark(items=100, batches=0)


if __name__ == "__main__":
    unittest.main()
