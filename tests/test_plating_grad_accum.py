"""Unit tests for plating_grad_accum RMS-damped micro-batch gradient accumulator."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cathode_copper_accum.cathode_tree_sum import CathodeTreeSumService, ReducedBatchStats
from cathode_copper_accum.copper_parity_probe import generate_tankhouse_cohort
from cathode_copper_accum.nodule_feature_norm import NoduleFeatureNormService
from cathode_copper_accum.plating_grad_accum import (
    AccumConfig,
    EpochFenceError,
    GradSnapshot,
    PeelRateWeights,
    PlatingGradAccumService,
)


class TestPlatingGradAccumService(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = NoduleFeatureNormService()
        self.tree = CathodeTreeSumService()
        raw = generate_tankhouse_cohort(count=12, seed=1506)
        self.norm.fit_tankhouse_snapshot(raw, epoch_id=0, fencing_token=0)
        self.normalized = self.norm.normalize_batch(raw, use_global_profile=True)

    def test_micro_batch_staging_matches_full_batch_commit_exactly(self) -> None:
        svc_full = PlatingGradAccumService()
        svc_micro = PlatingGradAccumService()
        w0 = svc_full.params

        full_red = self.tree.reduce_normalized_batch(self.normalized, w0.bias, w0.weights)
        svc_full.stage_reduced_batch("full", full_red, expected_epoch=0, expected_token=0)
        res_full = svc_full.commit_step(expected_epoch=0, expected_token=0, next_epoch_id=1)

        for idx in range(0, len(self.normalized), 3):
            part = self.tree.reduce_normalized_batch(
                self.normalized[idx : idx + 3], w0.bias, w0.weights
            )
            svc_micro.stage_reduced_batch(f"m{idx}", part, expected_epoch=0, expected_token=0)
        res_micro = svc_micro.commit_step(expected_epoch=0, expected_token=0, next_epoch_id=1)

        self.assertEqual(res_full.updated_params, res_micro.updated_params)
        self.assertEqual(res_full.raw_grad_norm, res_micro.raw_grad_norm)

    def test_l2_gradient_clipping_and_cycle_decay_schedule(self) -> None:
        svc = PlatingGradAccumService(
            AccumConfig(max_grad_norm=Decimal("0.5"), base_lr=Decimal("0.1"), cycle_decay=Decimal("0.25"))
        )
        huge = ReducedBatchStats(
            active_count=1,
            grad_bias_sum=Decimal("10.0"),
            grad_weight_sums=tuple(Decimal("10.0") for _ in range(5)),
            sq_residual_sum=Decimal("100.0"),
            bank_stats=(),
            grad_digest="huge",
        )
        svc.stage_reduced_batch("b1", huge, expected_epoch=0, expected_token=0)
        r1 = svc.commit_step(expected_epoch=0, expected_token=0, next_epoch_id=1)
        self.assertTrue(r1.was_clipped)
        self.assertEqual(r1.clipped_grad_norm, Decimal("0.5000000000000000"))

        svc.stage_reduced_batch("b2", huge, expected_epoch=1, expected_token=0)
        r2 = svc.commit_step(expected_epoch=1, expected_token=0, next_epoch_id=2)
        self.assertLess(r2.effective_lr, r1.effective_lr)

    def test_epoch_and_token_fencing_rejects_stale_stages(self) -> None:
        svc = PlatingGradAccumService()
        red = self.tree.reduce_normalized_batch(self.normalized, svc.params.bias, svc.params.weights)
        with self.assertRaises(EpochFenceError):
            svc.stage_reduced_batch("stale-ep", red, expected_epoch=1, expected_token=0)
        with self.assertRaises(EpochFenceError):
            svc.stage_reduced_batch("stale-tok", red, expected_epoch=0, expected_token=1)

    def test_staged_retraction_matches_batch_without_retracted_cell(self) -> None:
        svc_a = PlatingGradAccumService()
        svc_b = PlatingGradAccumService()
        full_red = self.tree.reduce_normalized_batch(self.normalized, svc_a.params.bias, svc_a.params.weights)
        svc_a.stage_reduced_batch("b1", full_red, expected_epoch=0, expected_token=0)
        delta = self.tree.compute_retraction_delta(self.normalized[2], svc_a.params.bias, svc_a.params.weights)
        svc_a.retract_staged_delta(delta, expected_epoch=0, expected_token=0)
        res_a = svc_a.commit_step(expected_epoch=0, expected_token=0)

        without_2 = [r for i, r in enumerate(self.normalized) if i != 2]
        red_b = self.tree.reduce_normalized_batch(without_2, svc_b.params.bias, svc_b.params.weights)
        svc_b.stage_reduced_batch("b1", red_b, expected_epoch=0, expected_token=0)
        res_b = svc_b.commit_step(expected_epoch=0, expected_token=0)
        self.assertEqual(res_a.updated_params, res_b.updated_params)

    def test_rollback_atomically_purges_staged_and_advances_fencing_token(self) -> None:
        svc = PlatingGradAccumService()
        snap0 = svc.snapshot()
        red = self.tree.reduce_normalized_batch(self.normalized, svc.params.bias, svc.params.weights)
        svc.stage_reduced_batch("b1", red, expected_epoch=0, expected_token=0)
        svc.commit_step(expected_epoch=0, expected_token=0, next_epoch_id=1)

        svc.stage_reduced_batch("inflight", red, expected_epoch=1, expected_token=0)
        self.assertGreater(svc.staged_count, 0)

        purged = svc.restore_snapshot(GradSnapshot.from_dict(snap0.to_dict()), new_fencing_token=1)
        self.assertEqual(purged, len(self.normalized))
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.params, PeelRateWeights.zeros(5))
        with self.assertRaises(EpochFenceError):
            svc.stage_reduced_batch("late", red, expected_epoch=0, expected_token=0)

    def test_empty_commit_preserves_weights(self) -> None:
        svc = PlatingGradAccumService()
        before = svc.params
        res = svc.commit_step(expected_epoch=0, expected_token=0, next_epoch_id=1)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.updated_params, before)


if __name__ == "__main__":
    unittest.main()
