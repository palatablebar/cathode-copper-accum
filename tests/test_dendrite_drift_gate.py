"""Unit tests for dendrite_drift_gate extreme score stability and quarantine."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cathode_copper_accum.cathode_tree_sum import BankReductionStat, ReducedBatchStats
from cathode_copper_accum.dendrite_drift_gate import (
    DendriteDriftGateService,
    DosingFenceError,
    DriftSnapshot,
    compute_shifted_bank_weights,
)


def _reduced_for_banks(
    bank_voltages: dict[str, Decimal],
    sq_res: Decimal = Decimal("0.04"),
) -> ReducedBatchStats:
    stats = tuple(
        BankReductionStat(
            cell_bank=bank,
            active_count=4,
            sum_sq_residual=sq_res * Decimal("4"),
            sum_peel_rate=Decimal("0.6"),
            sum_voltage_mv=volt * Decimal("4"),
            sum_current_density=Decimal("310.0") * Decimal("4"),
        )
        for bank, volt in sorted(bank_voltages.items())
    )
    return ReducedBatchStats(
        active_count=4 * len(stats),
        grad_bias_sum=Decimal("0"),
        grad_weight_sums=tuple(Decimal("0") for _ in range(5)),
        sq_residual_sum=sq_res * Decimal(4 * len(stats)),
        bank_stats=stats,
        grad_digest="drift-test",
    )


class TestDendriteDriftGateService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DendriteDriftGateService()

    def test_extreme_score_shifted_weights_no_overflow_and_shift_invariant(self) -> None:
        base = {
            "BANK-A": Decimal("1.0"),
            "BANK-B": Decimal("2.5"),
            "BANK-C": Decimal("0.5"),
        }
        high = {k: v + Decimal("1000.0") for k, v in base.items()}
        low = {k: v - Decimal("1000.0") for k, v in base.items()}

        w_base = compute_shifted_bank_weights(base)
        w_high = compute_shifted_bank_weights(high)
        w_low = compute_shifted_bank_weights(low)

        self.assertEqual(w_base, w_high)
        self.assertEqual(w_base, w_low)
        total = sum(w_high.values(), Decimal("0"))
        self.assertAlmostEqual(float(total), 1.0, places=9)

    def test_anomalous_voltage_spike_quarantines_outlier_bank_only(self) -> None:
        reduced = _reduced_for_banks(
            {
                "BANK-A": Decimal("288.0"),
                "BANK-B": Decimal("292.0"),
                "BANK-C": Decimal("440.0"),
            }
        )
        verdict = self.svc.evaluate_reduced_batch(
            reduced,
            dosing_version="dose-v1.0",
            expected_epoch=0,
            expected_token=0,
            next_epoch_id=1,
        )
        self.assertEqual(verdict.quarantined_banks, ("BANK-C",))
        self.assertFalse(verdict.gate_passed)
        self.assertLess(verdict.healthy_fleet_mean_severity, Decimal("1.0"))

    def test_dosing_version_mismatch_and_stale_fence_rejected(self) -> None:
        reduced = _reduced_for_banks({"BANK-A": Decimal("290.0")})
        with self.assertRaises(DosingFenceError):
            self.svc.evaluate_reduced_batch(
                reduced,
                dosing_version="dose-v2.0",
                expected_epoch=0,
                expected_token=0,
            )
        with self.assertRaises(DosingFenceError):
            self.svc.evaluate_reduced_batch(
                reduced,
                dosing_version="dose-v1.0",
                expected_epoch=3,
                expected_token=0,
            )

    def test_rollback_restores_clean_state_and_clears_quarantine(self) -> None:
        snap0 = self.svc.snapshot()
        spike = _reduced_for_banks({"BANK-A": Decimal("288.0"), "BANK-C": Decimal("445.0")})
        self.svc.evaluate_reduced_batch(
            spike, dosing_version="dose-v1.0", expected_epoch=0, expected_token=0, next_epoch_id=1
        )
        self.assertIn("BANK-C", self.svc.quarantined_banks)

        self.svc.restore_snapshot(DriftSnapshot.from_dict(snap0.to_dict()), new_fencing_token=2)
        self.assertEqual(self.svc.quarantined_banks, ())
        self.assertEqual(self.svc.epoch_id, 0)
        self.assertEqual(self.svc.fencing_token, 2)
        with self.assertRaises(DosingFenceError):
            self.svc.evaluate_reduced_batch(
                spike, dosing_version="dose-v1.0", expected_epoch=0, expected_token=0
            )

    def test_dosing_version_upgrade_and_empty_batch_pass(self) -> None:
        self.svc.advance_dosing_version("dose-v2.0", expected_epoch=0, expected_token=0)
        empty = ReducedBatchStats(0, Decimal("0"), tuple(Decimal("0") for _ in range(5)), Decimal("0"), (), "e")
        verdict = self.svc.evaluate_reduced_batch(
            empty, dosing_version="dose-v2.0", expected_epoch=0, expected_token=0, next_epoch_id=1
        )
        self.assertTrue(verdict.gate_passed)
        self.assertEqual(verdict.dosing_version, "dose-v2.0")

    def test_non_positive_temperature_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_shifted_bank_weights({"BANK-A": Decimal("1.0")}, temperature=Decimal("0"))


if __name__ == "__main__":
    unittest.main()
