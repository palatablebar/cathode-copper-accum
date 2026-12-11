"""RMS-damped micro-batch gradient accumulation and epoch-fenced rollback service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from cathode_copper_accum.cathode_tree_sum.contracts import (
    ReducedBatchStats,
    RetractionDelta,
)

from .contracts import (
    AccumConfig,
    EpochFenceError,
    GradCommitResult,
    GradSnapshot,
    PeelRateWeights,
)


class PlatingGradAccumService:
    """Accumulates micro-batch cathode peel-rate gradients with RMS damping and fencing."""

    def __init__(
        self,
        config: AccumConfig | None = None,
        initial_params: PeelRateWeights | None = None,
        dosing_version: str = "dose-v1.0",
    ) -> None:
        self._config = config or AccumConfig()
        dim = self._config.feature_dim
        self._params = initial_params or PeelRateWeights.zeros(dim)
        if len(self._params.weights) != dim:
            raise ValueError("initial_params weight dimension mismatch")
        self._rms_bias_sq = Decimal("0")
        self._rms_weight_sq = tuple(Decimal("0") for _ in range(dim))
        self._epoch_id = 0
        self._fencing_token = 0
        self._cycle_index = 0
        self._dosing_version = dosing_version
        self._staged_count = 0
        self._staged_bias_sum = Decimal("0")
        self._staged_weight_sums = tuple(Decimal("0") for _ in range(dim))
        self._staged_batch_keys: list[str] = []

    @property
    def params(self) -> PeelRateWeights:
        return self._params

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def fencing_token(self) -> int:
        return self._fencing_token

    @property
    def cycle_index(self) -> int:
        return self._cycle_index

    @property
    def staged_count(self) -> int:
        return self._staged_count

    @property
    def staged_batch_keys(self) -> tuple[str, ...]:
        return tuple(self._staged_batch_keys)

    def _verify_fence(self, expected_epoch: int, expected_token: int) -> None:
        if expected_epoch != self._epoch_id or expected_token != self._fencing_token:
            raise EpochFenceError(
                f"stale epoch/token: got ({expected_epoch}, {expected_token}), "
                f"expected ({self._epoch_id}, {self._fencing_token})"
            )

    def stage_reduced_batch(
        self,
        batch_key: str,
        reduced: ReducedBatchStats,
        expected_epoch: int,
        expected_token: int,
    ) -> int:
        """Stage a pairwise-reduced micro-batch into the current epoch accumulator."""
        self._verify_fence(expected_epoch, expected_token)
        if len(reduced.grad_weight_sums) != self._config.feature_dim:
            raise ValueError("reduced gradient dimension mismatch")
        if reduced.active_count <= 0:
            return self._staged_count

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            self._staged_count += reduced.active_count
            self._staged_bias_sum = self._staged_bias_sum + reduced.grad_bias_sum
            self._staged_weight_sums = tuple(
                cur + add
                for cur, add in zip(self._staged_weight_sums, reduced.grad_weight_sums)
            )
            self._staged_batch_keys.append(batch_key)
        return self._staged_count

    def retract_staged_delta(
        self,
        delta: RetractionDelta,
        expected_epoch: int,
        expected_token: int,
    ) -> int:
        """Subtract a retracted cell's exact gradient delta from staged buffers."""
        self._verify_fence(expected_epoch, expected_token)
        if self._staged_count <= 0:
            raise ValueError("no staged gradients available for retraction")
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            self._staged_count -= 1
            self._staged_bias_sum = self._staged_bias_sum - delta.grad_bias_delta
            self._staged_weight_sums = tuple(
                cur - sub
                for cur, sub in zip(self._staged_weight_sums, delta.grad_weight_deltas)
            )
        return self._staged_count

    def purge_staged(self) -> int:
        """Discard all uncommitted staged gradients and return cleared count."""
        cleared = self._staged_count
        dim = self._config.feature_dim
        self._staged_count = 0
        self._staged_bias_sum = Decimal("0")
        self._staged_weight_sums = tuple(Decimal("0") for _ in range(dim))
        self._staged_batch_keys.clear()
        return cleared

    def commit_step(
        self,
        expected_epoch: int,
        expected_token: int,
        next_epoch_id: int | None = None,
        dosing_version: str | None = None,
    ) -> GradCommitResult:
        """Apply L2-clipped RMS-damped step with cycle-decay LR and clear staged state."""
        self._verify_fence(expected_epoch, expected_token)
        q_step = self._config.weight_quant
        if self._staged_count <= 0:
            new_epoch = self._epoch_id + 1 if next_epoch_id is None else next_epoch_id
            self._epoch_id = new_epoch
            if dosing_version is not None:
                self._dosing_version = dosing_version
            return GradCommitResult(
                epoch_id=self._epoch_id,
                fencing_token=self._fencing_token,
                cycle_index=self._cycle_index,
                active_count=0,
                effective_lr=Decimal("0").quantize(q_step),
                raw_grad_norm=Decimal("0").quantize(q_step),
                clipped_grad_norm=Decimal("0").quantize(q_step),
                was_clipped=False,
                updated_params=self._params,
            )

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            count_dec = Decimal(self._staged_count)
            mean_bias = self._staged_bias_sum / count_dec
            mean_weights = tuple(val / count_dec for val in self._staged_weight_sums)

            norm_sq = mean_bias * mean_bias + sum(
                (val * val for val in mean_weights), Decimal("0")
            )
            raw_norm = norm_sq.sqrt() if norm_sq > Decimal("0") else Decimal("0")
            max_norm = self._config.max_grad_norm
            was_clipped = raw_norm > max_norm and raw_norm > Decimal("0")
            clip_factor = (max_norm / raw_norm) if was_clipped else Decimal("1")

            adj_bias = mean_bias * clip_factor
            adj_weights = tuple(val * clip_factor for val in mean_weights)
            clipped_norm = max_norm if was_clipped else raw_norm

            beta = self._config.rms_beta
            one_minus_beta = Decimal("1") - beta
            eps = self._config.rms_eps
            new_rms_bias = beta * self._rms_bias_sq + one_minus_beta * (adj_bias * adj_bias)
            new_rms_weights = tuple(
                beta * old_sq + one_minus_beta * (g_val * g_val)
                for old_sq, g_val in zip(self._rms_weight_sq, adj_weights)
            )

            eff_lr = self._config.base_lr / (
                Decimal("1") + self._config.cycle_decay * Decimal(self._cycle_index)
            )
            next_bias = (
                self._params.bias - eff_lr * adj_bias / (new_rms_bias.sqrt() + eps)
            ).quantize(q_step)
            next_weights = tuple(
                (
                    w_val - eff_lr * g_val / (rms_sq.sqrt() + eps)
                ).quantize(q_step)
                for w_val, g_val, rms_sq in zip(
                    self._params.weights, adj_weights, new_rms_weights
                )
            )

            self._params = PeelRateWeights(bias=next_bias, weights=next_weights)
            self._rms_bias_sq = new_rms_bias.quantize(q_step)
            self._rms_weight_sq = tuple(val.quantize(q_step) for val in new_rms_weights)
            applied_count = self._staged_count
            self._cycle_index += 1
            self._epoch_id = (
                self._epoch_id + 1 if next_epoch_id is None else next_epoch_id
            )
            if dosing_version is not None:
                self._dosing_version = dosing_version
            self.purge_staged()

            return GradCommitResult(
                epoch_id=self._epoch_id,
                fencing_token=self._fencing_token,
                cycle_index=self._cycle_index,
                active_count=applied_count,
                effective_lr=eff_lr.quantize(q_step),
                raw_grad_norm=raw_norm.quantize(q_step),
                clipped_grad_norm=clipped_norm.quantize(q_step),
                was_clipped=was_clipped,
                updated_params=self._params,
            )

    def snapshot(self) -> GradSnapshot:
        """Export current optimizer and parameter state for epoch persistence."""
        return GradSnapshot(
            epoch_id=self._epoch_id,
            fencing_token=self._fencing_token,
            cycle_index=self._cycle_index,
            dosing_version=self._dosing_version,
            params=self._params,
            rms_bias_sq=self._rms_bias_sq,
            rms_weight_sq=self._rms_weight_sq,
        )

    def restore_snapshot(self, snapshot: GradSnapshot, new_fencing_token: int) -> int:
        """Atomically purge staged gradients, restore epoch checkpoint, and advance token."""
        purged = self.purge_staged()
        self._epoch_id = snapshot.epoch_id
        self._fencing_token = new_fencing_token
        self._cycle_index = snapshot.cycle_index
        self._dosing_version = snapshot.dosing_version
        self._params = snapshot.params
        self._rms_bias_sq = snapshot.rms_bias_sq
        self._rms_weight_sq = snapshot.rms_weight_sq
        return purged
