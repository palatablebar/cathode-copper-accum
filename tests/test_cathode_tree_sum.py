"""Unit tests for cathode_tree_sum balanced pairwise binary-tree Decimal reduction."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from cathode_copper_accum.cathode_tree_sum import (
    CathodeTreeSumService,
    balanced_tree_sum_decimals,
    balanced_tree_sum_vectors,
)
from cathode_copper_accum.copper_parity_probe import generate_tankhouse_cohort
from cathode_copper_accum.nodule_feature_norm import NoduleFeatureNormService


class TestCathodeTreeSumService(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = CathodeTreeSumService()
        self.norm = NoduleFeatureNormService()
        raw = generate_tankhouse_cohort(count=18, seed=1506)
        self.norm.fit_tankhouse_snapshot(raw, epoch_id=0, fencing_token=0)
        self.normalized = self.norm.normalize_batch(raw, use_global_profile=True)
        self.bias = Decimal("0.05")
        self.weights = (
            Decimal("0.1"),
            Decimal("-0.08"),
            Decimal("0.03"),
            Decimal("-0.12"),
            Decimal("0.07"),
        )

    def test_balanced_pairwise_tree_sum_exactness(self) -> None:
        vals = [Decimal("1e15"), Decimal("0.1234567890123456"), Decimal("-1e15")]
        total = balanced_tree_sum_decimals(vals, precision=32)
        self.assertEqual(total, Decimal("0.1234567890123456"))
        vec_sum = balanced_tree_sum_vectors(
            [(Decimal("1.5"), Decimal("-2.25")), (Decimal("0.5"), Decimal("1.25"))],
            dim=2,
        )
        self.assertEqual(vec_sum, (Decimal("2.0"), Decimal("-1.00")))

    def test_single_micro_full_and_shuffled_reduction_exact_equivalence(self) -> None:
        full_red = self.tree.reduce_normalized_batch(self.normalized, self.bias, self.weights)

        single_parts = [
            self.tree.reduce_normalized_batch([row], self.bias, self.weights)
            for row in self.normalized
        ]
        single_merged = self.tree.merge_reduced_batches(single_parts)

        shuffled = list(self.normalized)
        random.Random(99).shuffle(shuffled)
        micro_parts = [
            self.tree.reduce_normalized_batch(shuffled[i : i + 4], self.bias, self.weights)
            for i in range(0, len(shuffled), 4)
        ]
        micro_merged = self.tree.merge_reduced_batches(micro_parts)

        self.assertEqual(full_red.grad_digest, single_merged.grad_digest)
        self.assertEqual(full_red.grad_digest, micro_merged.grad_digest)
        self.assertEqual(full_red.grad_weight_sums, micro_merged.grad_weight_sums)
        self.assertEqual(full_red.bank_stats, micro_merged.bank_stats)

    def test_late_cell_retraction_delta_matches_recomputation_exactly(self) -> None:
        full_red = self.tree.reduce_normalized_batch(self.normalized, self.bias, self.weights)
        victim = self.normalized[5]
        delta = self.tree.compute_retraction_delta(victim, self.bias, self.weights)
        after_retract = self.tree.apply_retraction(full_red, delta)

        remaining = [row for idx, row in enumerate(self.normalized) if idx != 5]
        recomputed = self.tree.reduce_normalized_batch(remaining, self.bias, self.weights)

        self.assertEqual(after_retract.active_count, recomputed.active_count)
        self.assertEqual(after_retract.grad_bias_sum, recomputed.grad_bias_sum)
        self.assertEqual(after_retract.grad_weight_sums, recomputed.grad_weight_sums)
        self.assertEqual(after_retract.grad_digest, recomputed.grad_digest)
        self.assertEqual(after_retract.bank_stats, recomputed.bank_stats)

    def test_empty_batch_and_merge_empty_returns_zero_stats(self) -> None:
        empty = self.tree.reduce_normalized_batch([], self.bias, self.weights)
        self.assertEqual(empty.active_count, 0)
        self.assertEqual(empty.grad_bias_sum, Decimal("0"))
        merged = self.tree.merge_reduced_batches([empty, empty], dim=5)
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.grad_digest, empty.grad_digest)

    def test_dimension_mismatch_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.tree.build_leaf(self.normalized[0], self.bias, (Decimal("0"), Decimal("1")))

    def test_retraction_from_empty_raises_value_error(self) -> None:
        empty = self.tree.reduce_normalized_batch([], self.bias, self.weights)
        delta = self.tree.compute_retraction_delta(self.normalized[0], self.bias, self.weights)
        with self.assertRaises(ValueError):
            self.tree.apply_retraction(empty, delta)


if __name__ == "__main__":
    unittest.main()
