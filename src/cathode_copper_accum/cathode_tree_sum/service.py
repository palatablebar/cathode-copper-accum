"""Balanced pairwise binary-tree Decimal(prec=32) reduction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from cathode_copper_accum.nodule_feature_norm.contracts import NormalizedReading

from .contracts import (
    BankReductionStat,
    ReducedBatchStats,
    RetractionDelta,
    SampleGradientLeaf,
    TreeSumConfig,
)


def balanced_tree_sum_decimals(values: Sequence[Decimal], precision: int = 32) -> Decimal:
    """Reduce a sequence of Decimals via an iterative balanced pairwise binary tree."""
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_HALF_EVEN
        level = list(values)
        while len(level) > 1:
            level = [
                (level[i] + level[i + 1]) if (i + 1 < len(level)) else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]


def balanced_tree_sum_vectors(
    vectors: Sequence[tuple[Decimal, ...]], dim: int, precision: int = 32
) -> tuple[Decimal, ...]:
    """Reduce a sequence of equal-length Decimal vectors via balanced pairwise tree."""
    if not vectors:
        return tuple(Decimal("0") for _ in range(dim))
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_HALF_EVEN
        level = list(vectors)
        while len(level) > 1:
            level = [
                tuple(level[i][c] + level[i + 1][c] for c in range(dim))
                if (i + 1 < len(level))
                else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]


def _digest_reduced(
    active_count: int, bias_sum: Decimal, weight_sums: tuple[Decimal, ...], sq_sum: Decimal
) -> str:
    payload = {
        "active_count": active_count,
        "grad_bias_sum": str(bias_sum),
        "grad_weight_sums": [str(v) for v in weight_sums],
        "sq_residual_sum": str(sq_sum),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CathodeTreeSumService:
    """Computes exact canonical pairwise-tree reductions and retraction deltas."""

    def __init__(self, config: TreeSumConfig | None = None) -> None:
        self._config = config or TreeSumConfig()

    @property
    def config(self) -> TreeSumConfig:
        return self._config

    def _empty_reduced(self, dim: int) -> ReducedBatchStats:
        zero = Decimal("0").quantize(self._config.leaf_quant)
        zero_vec = tuple(zero for _ in range(dim))
        return ReducedBatchStats(0, zero, zero_vec, zero, (), _digest_reduced(0, zero, zero_vec, zero))

    def build_leaf(
        self, reading: NormalizedReading, bias: Decimal, weights: Sequence[Decimal]
    ) -> SampleGradientLeaf:
        """Compute quantized per-sample squared-error gradient leaf for peel rate."""
        if len(weights) != len(reading.features):
            raise ValueError("weight vector length must match feature dimension")
        q = self._config.leaf_quant
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            pred = bias + sum((w * f for w, f in zip(weights, reading.features)), Decimal("0"))
            res = pred - reading.peel_rate
            two_res = Decimal("2") * res
            grad_bias = two_res.quantize(q)
            grad_weights = tuple((two_res * f).quantize(q) for f in reading.features)
            sq_res = (res * res).quantize(q)
            return SampleGradientLeaf(
                reading.canonical_key(),
                reading.cell_bank,
                grad_bias,
                grad_weights,
                sq_res,
                reading.peel_rate.quantize(q),
                reading.cell_voltage_mv.quantize(q),
                reading.current_density.quantize(q),
            )

    def reduce_normalized_batch(
        self, readings: Sequence[NormalizedReading], bias: Decimal, weights: Sequence[Decimal]
    ) -> ReducedBatchStats:
        """Sort readings canonically and reduce exact gradients via pairwise tree."""
        if not readings:
            return self._empty_reduced(len(weights))
        ordered = sorted(readings, key=lambda item: item.canonical_key())
        leaves = [self.build_leaf(item, bias, weights) for item in ordered]
        prec, q, dim = self._config.decimal_precision, self._config.leaf_quant, len(weights)

        bias_sum = balanced_tree_sum_decimals([x.grad_bias for x in leaves], prec).quantize(q)
        w_sums = tuple(
            v.quantize(q) for v in balanced_tree_sum_vectors([x.grad_weights for x in leaves], dim, prec)
        )
        sq_sum = balanced_tree_sum_decimals([x.sq_residual for x in leaves], prec).quantize(q)

        groups: dict[str, list[SampleGradientLeaf]] = {}
        for leaf in leaves:
            groups.setdefault(leaf.cell_bank, []).append(leaf)
        bank_stats = tuple(
            BankReductionStat(
                bank_id,
                len(grp),
                balanced_tree_sum_decimals([g.sq_residual for g in grp], prec).quantize(q),
                balanced_tree_sum_decimals([g.peel_rate for g in grp], prec).quantize(q),
                balanced_tree_sum_decimals([g.cell_voltage_mv for g in grp], prec).quantize(q),
                balanced_tree_sum_decimals([g.current_density for g in grp], prec).quantize(q),
            )
            for bank_id, grp in sorted(groups.items())
        )
        return ReducedBatchStats(
            len(leaves), bias_sum, w_sums, sq_sum, bank_stats, _digest_reduced(len(leaves), bias_sum, w_sums, sq_sum)
        )

    def merge_reduced_batches(
        self, batches: Sequence[ReducedBatchStats], dim: int | None = None
    ) -> ReducedBatchStats:
        """Merge micro-batch or shard reductions via balanced pairwise binary tree."""
        non_empty = [b for b in batches if b.active_count > 0]
        if not non_empty:
            return self._empty_reduced(self._config.feature_dim if dim is None else dim)

        prec, q = self._config.decimal_precision, self._config.leaf_quant
        actual_dim = len(non_empty[0].grad_weight_sums)
        total = sum(b.active_count for b in non_empty)
        bias_sum = balanced_tree_sum_decimals([b.grad_bias_sum for b in non_empty], prec).quantize(q)
        w_sums = tuple(
            v.quantize(q)
            for v in balanced_tree_sum_vectors([b.grad_weight_sums for b in non_empty], actual_dim, prec)
        )
        sq_sum = balanced_tree_sum_decimals([b.sq_residual_sum for b in non_empty], prec).quantize(q)

        by_bank: dict[str, list[BankReductionStat]] = {}
        for batch in non_empty:
            for stat in batch.bank_stats:
                by_bank.setdefault(stat.cell_bank, []).append(stat)
        merged_banks = tuple(
            BankReductionStat(
                bank_id,
                sum(e.active_count for e in entries),
                balanced_tree_sum_decimals([e.sum_sq_residual for e in entries], prec).quantize(q),
                balanced_tree_sum_decimals([e.sum_peel_rate for e in entries], prec).quantize(q),
                balanced_tree_sum_decimals([e.sum_voltage_mv for e in entries], prec).quantize(q),
                balanced_tree_sum_decimals([e.sum_current_density for e in entries], prec).quantize(q),
            )
            for bank_id, entries in sorted(by_bank.items())
        )
        return ReducedBatchStats(
            total, bias_sum, w_sums, sq_sum, merged_banks, _digest_reduced(total, bias_sum, w_sums, sq_sum)
        )

    def compute_retraction_delta(
        self, reading: NormalizedReading, bias: Decimal, weights: Sequence[Decimal]
    ) -> RetractionDelta:
        """Compute exact delta to subtract for a retracted cathode reading."""
        leaf = self.build_leaf(reading, bias, weights)
        key_str = f"{leaf.canonical_key[0]}:{leaf.canonical_key[1]}:{leaf.canonical_key[2]}"
        return RetractionDelta(
            key_str,
            leaf.cell_bank,
            leaf.grad_bias,
            leaf.grad_weights,
            leaf.sq_residual,
            leaf.peel_rate,
            leaf.cell_voltage_mv,
            leaf.current_density,
        )

    def apply_retraction(
        self, reduced: ReducedBatchStats, delta: RetractionDelta
    ) -> ReducedBatchStats:
        """Subtract a retracted cell delta from reduced stats with exact precision."""
        if reduced.active_count <= 0:
            raise ValueError("cannot retract from empty reduced batch")
        q = self._config.leaf_quant
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            new_count = reduced.active_count - 1
            new_bias = (reduced.grad_bias_sum - delta.grad_bias_delta).quantize(q)
            new_weights = tuple(
                (w - d).quantize(q) for w, d in zip(reduced.grad_weight_sums, delta.grad_weight_deltas)
            )
            new_sq = (reduced.sq_residual_sum - delta.sq_residual_delta).quantize(q)
            updated_banks: list[BankReductionStat] = []
            for s in reduced.bank_stats:
                if s.cell_bank != delta.cell_bank:
                    updated_banks.append(s)
                elif s.active_count - 1 > 0:
                    updated_banks.append(
                        BankReductionStat(
                            s.cell_bank,
                            s.active_count - 1,
                            (s.sum_sq_residual - delta.sq_residual_delta).quantize(q),
                            (s.sum_peel_rate - delta.peel_rate_delta).quantize(q),
                            (s.sum_voltage_mv - delta.voltage_mv_delta).quantize(q),
                            (s.sum_current_density - delta.current_density_delta).quantize(q),
                        )
                    )
        return ReducedBatchStats(
            new_count, new_bias, new_weights, new_sq, tuple(updated_banks),
            _digest_reduced(new_count, new_bias, new_weights, new_sq),
        )
