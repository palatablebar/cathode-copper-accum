"""Unit tests for nodule_feature_norm IQR-midpoint anchored normalization."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cathode_copper_accum.cellhouse_slice import CellReading
from cathode_copper_accum.nodule_feature_norm import (
    NoduleFeatureNormService,
    NormSnapshot,
)


def _cohort(offset: float = 0.0) -> list[CellReading]:
    vals = [
        ("R1", "BANK-A", 1, 280.0, 42.0, 165.0, 0.70, 275.0, 0.10),
        ("R2", "BANK-A", 2, 295.0, 44.5, 172.0, 0.85, 286.0, 0.14),
        ("R3", "BANK-B", 1, 310.0, 46.0, 178.0, 0.95, 295.0, 0.18),
        ("R4", "BANK-B", 2, 325.0, 48.0, 185.0, 1.10, 308.0, 0.24),
        ("R5", "BANK-A", 3, 340.0, 49.5, 190.0, 1.25, 318.0, 0.29),
    ]
    return [
        CellReading(
            reading_id=rid,
            cell_bank=bank,
            cathode_slot=slot,
            harvest_ts=1000.0 + slot,
            current_density=cd + offset,
            cu_conc_gl=cu + offset,
            h2so4_conc_gl=acid + offset,
            additive_ratio=add,
            cell_voltage_mv=volt + offset,
            peel_rate=peel,
        )
        for rid, bank, slot, cd, cu, acid, add, volt, peel in vals
    ]


class TestNoduleFeatureNormService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = NoduleFeatureNormService()

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_rows = _cohort(offset=0.0)
        shifted_rows = _cohort(offset=1_000_000_000.0)

        p_base = self.svc.fit_profile(base_rows)
        p_shift = self.svc.fit_profile(shifted_rows)
        for s_a, s_b in zip(p_base.feature_stats, p_shift.feature_stats):
            self.assertEqual(s_a.scale, s_b.scale)

        n_base = self.svc.normalize_batch(base_rows, profile_override=p_base)
        n_shift = self.svc.normalize_batch(shifted_rows, profile_override=p_shift)
        for r_a, r_b in zip(n_base, n_shift):
            self.assertEqual(r_a.features, r_b.features)

    def test_zero_variance_channel_guarded_without_division_error(self) -> None:
        const_rows = [
            CellReading(f"C{i}", "BANK-A", i, 100.0, 300.0, 45.0, 175.0, 0.9, 290.0, 0.15)
            for i in range(4)
        ]
        profile = self.svc.fit_profile(const_rows)
        self.assertTrue(all(stat.zero_variance for stat in profile.feature_stats))
        normed = self.svc.normalize_batch(const_rows, profile_override=profile)
        for row in normed:
            self.assertTrue(all(val == Decimal("0") for val in row.features))

    def test_empty_bank_and_all_padded_safe_fallback(self) -> None:
        padded_only = [
            CellReading("P1", "BANK-E", 1, 100.0, 300.0, 45.0, 175.0, 0.9, 290.0, 0.1, is_padding=True)
        ]
        empty_prof = self.svc.fit_profile(padded_only, bank_id="BANK-E")
        self.assertTrue(empty_prof.empty_bank)
        self.assertEqual(empty_prof.sample_count, 0)
        sample = _cohort()[0]
        normed = self.svc.normalize_reading(sample, profile=empty_prof)
        self.assertTrue(all(val == Decimal("0") for val in normed.features))

    def test_permutation_invariance_of_profile_fitting(self) -> None:
        rows = _cohort()
        p1 = self.svc.fit_profile(rows)
        p2 = self.svc.fit_profile(list(reversed(rows)))
        self.assertEqual(p1.to_dict(), p2.to_dict())

    def test_snapshot_roundtrip_and_rollback_restore_fencing(self) -> None:
        rows_v1 = _cohort(offset=0.0)
        snap_v1 = self.svc.fit_tankhouse_snapshot(rows_v1, epoch_id=1, fencing_token=0)
        serialized = snap_v1.to_dict()

        rows_v2 = _cohort(offset=500.0)
        self.svc.fit_tankhouse_snapshot(rows_v2, epoch_id=2, fencing_token=0)
        self.assertEqual(self.svc.epoch_id, 2)

        restored = NormSnapshot.from_dict(serialized)
        self.svc.restore_snapshot(restored, new_fencing_token=3)
        self.assertEqual(self.svc.epoch_id, 1)
        self.assertEqual(self.svc.fencing_token, 3)
        self.assertEqual(self.svc.snapshot().global_profile.to_dict(), snap_v1.global_profile.to_dict())

    def test_per_bank_profile_normalization_fallback(self) -> None:
        rows = _cohort()
        self.svc.fit_tankhouse_snapshot(rows, epoch_id=1, fencing_token=0)
        known = self.svc.normalize_reading(rows[0])
        unknown_bank = CellReading("U1", "BANK-UNKNOWN", 1, 100.0, 310.0, 46.0, 178.0, 0.9, 295.0, 0.2)
        fallback = self.svc.normalize_reading(unknown_bank)
        self.assertEqual(len(known.features), 5)
        self.assertEqual(len(fallback.features), 5)


if __name__ == "__main__":
    unittest.main()
