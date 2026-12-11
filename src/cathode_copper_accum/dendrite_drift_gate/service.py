"""Dendrite short-circuit drift gating with max-shifted exponential weighting."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping

from cathode_copper_accum.cathode_tree_sum.contracts import BankReductionStat, ReducedBatchStats

from .contracts import (
    BankDriftRecord,
    DosingFenceError,
    DriftGateConfig,
    DriftGateVerdict,
    DriftSnapshot,
)


def compute_shifted_bank_weights(
    raw_scores: Mapping[str, Decimal],
    temperature: Decimal = Decimal("1.25"),
    quant_step: Decimal = Decimal("1e-12"),
    precision: int = 32,
) -> dict[str, Decimal]:
    """Compute overflow/underflow-safe shift-invariant normalized bank weights."""
    if not raw_scores:
        return {}
    if temperature <= Decimal("0"):
        raise ValueError("temperature must be strictly positive")

    keys = sorted(raw_scores.keys())
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_HALF_EVEN
        max_score = max(raw_scores[k] for k in keys)
        exps: dict[str, Decimal] = {}
        total = Decimal("0")
        for k in keys:
            scaled = (raw_scores[k] - max_score) / temperature
            exp_val = Decimal("0") if scaled < Decimal("-700") else Decimal(repr(math.exp(float(scaled))))
            exps[k] = exp_val
            total += exp_val
        if total <= Decimal("0"):
            uniform = (Decimal("1") / Decimal(len(keys))).quantize(quant_step)
            return {k: uniform for k in keys}
        return {k: (exps[k] / total).quantize(quant_step) for k in keys}


class DendriteDriftGateService:
    """Monitors cross-batch dendrite short-circuit drift and quarantines outlier banks."""

    def __init__(
        self, config: DriftGateConfig | None = None, dosing_version: str = "dose-v1.0"
    ) -> None:
        self._config = config or DriftGateConfig()
        self._epoch_id = 0
        self._fencing_token = 0
        self._dosing_version = dosing_version
        self._bank_ema: dict[str, Decimal] = {}
        self._quarantined: set[str] = set()

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def fencing_token(self) -> int:
        return self._fencing_token

    @property
    def dosing_version(self) -> str:
        return self._dosing_version

    @property
    def quarantined_banks(self) -> tuple[str, ...]:
        return tuple(sorted(self._quarantined))

    def _compute_bank_severity(self, stat: BankReductionStat) -> Decimal:
        q = self._config.score_quant
        if stat.active_count <= 0:
            return Decimal("0").quantize(q)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            cnt = Decimal(stat.active_count)
            volt_excess = max(
                Decimal("0"),
                (stat.sum_voltage_mv / cnt - self._config.baseline_voltage_mv)
                / self._config.voltage_scale_mv,
            )
            dens_excess = (
                abs(stat.sum_current_density / cnt - self._config.baseline_density)
                / self._config.density_scale
            )
            mean_sq = stat.sum_sq_residual / cnt
            res_term = mean_sq.sqrt() if mean_sq > Decimal("0") else Decimal("0")
            return (volt_excess + Decimal("0.5") * dens_excess + Decimal("1.5") * res_term).quantize(q)

    def advance_dosing_version(
        self, new_dosing_version: str, expected_epoch: int, expected_token: int
    ) -> None:
        """Install a new additive dosing version under epoch and token fencing."""
        if expected_epoch != self._epoch_id or expected_token != self._fencing_token:
            raise DosingFenceError(
                f"stale dosing fence: got ({expected_epoch}, {expected_token})"
            )
        self._dosing_version = new_dosing_version

    def evaluate_reduced_batch(
        self,
        reduced: ReducedBatchStats,
        dosing_version: str,
        expected_epoch: int,
        expected_token: int,
        next_epoch_id: int | None = None,
        allow_dosing_upgrade: bool = False,
    ) -> DriftGateVerdict:
        """Evaluate dendrite drift across banks, update EMA, and quarantine outliers."""
        if expected_epoch != self._epoch_id or expected_token != self._fencing_token:
            raise DosingFenceError(
                f"stale drift fence: ({expected_epoch}, {expected_token}) != ({self._epoch_id}, {self._fencing_token})"
            )
        if dosing_version != self._dosing_version:
            if allow_dosing_upgrade:
                self._dosing_version = dosing_version
            else:
                raise DosingFenceError(
                    f"dosing mismatch: got {dosing_version!r}, active {self._dosing_version!r}"
                )

        q = self._config.score_quant
        if not reduced.bank_stats:
            if next_epoch_id is not None:
                self._epoch_id = next_epoch_id
            return DriftGateVerdict(
                self._epoch_id, self._fencing_token, self._dosing_version, (),
                self.quarantined_banks, Decimal("0").quantize(q), len(self._quarantined) == 0,
            )

        raw_scores = {s.cell_bank: self._compute_bank_severity(s) for s in reduced.bank_stats}
        counts = {s.cell_bank: s.active_count for s in reduced.bank_stats}
        weights = compute_shifted_bank_weights(
            raw_scores, self._config.temperature, q, self._config.decimal_precision
        )

        alpha, inv_alpha = self._config.ema_alpha, Decimal("1") - self._config.ema_alpha
        records: list[BankDriftRecord] = []
        healthy: list[Decimal] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            for bank_id in sorted(raw_scores):
                raw_sev = raw_scores[bank_id]
                prev = self._bank_ema.get(bank_id)
                new_ema = raw_sev if prev is None else (alpha * raw_sev + inv_alpha * prev).quantize(q)
                if raw_sev >= self._config.quarantine_threshold or new_ema >= self._config.quarantine_threshold:
                    self._quarantined.add(bank_id)
                else:
                    self._bank_ema[bank_id] = new_ema
                    healthy.append(raw_sev)
                records.append(
                    BankDriftRecord(
                        bank_id, raw_sev, new_ema, weights[bank_id],
                        bank_id in self._quarantined, counts[bank_id],
                    )
                )
            fleet_mean = (
                (sum(healthy, Decimal("0")) / Decimal(len(healthy))).quantize(q)
                if healthy
                else Decimal("0").quantize(q)
            )

        if next_epoch_id is not None:
            self._epoch_id = next_epoch_id
        return DriftGateVerdict(
            self._epoch_id, self._fencing_token, self._dosing_version,
            tuple(records), self.quarantined_banks, fleet_mean, len(self._quarantined) == 0,
        )

    def snapshot(self) -> DriftSnapshot:
        """Export current drift gate EMA and quarantine state for epoch persistence."""
        return DriftSnapshot(
            self._epoch_id, self._fencing_token, self._dosing_version,
            dict(self._bank_ema), self.quarantined_banks,
        )

    def restore_snapshot(self, snapshot: DriftSnapshot, new_fencing_token: int) -> None:
        """Atomically restore drift gate state on epoch rollback and install new token."""
        self._epoch_id = snapshot.epoch_id
        self._fencing_token = new_fencing_token
        self._dosing_version = snapshot.dosing_version
        self._bank_ema = dict(snapshot.bank_ema)
        self._quarantined = set(snapshot.quarantined_banks)
