"""IQR-midpoint anchored shift-invariant normalization service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from cathode_copper_accum.cellhouse_slice.contracts import FEATURE_NAMES, CellReading

from .contracts import (
    BankNormProfile,
    FeatureAnchorStats,
    NormConfig,
    NormSnapshot,
    NormalizedReading,
)


def to_exact_decimal(value: float | int | Decimal | str) -> Decimal:
    """Convert numeric input into Decimal without binary float drift noise."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        return Decimal(value)
    return Decimal(repr(float(value)))


def _linear_quantile(sorted_vals: Sequence[Decimal], prob: Decimal) -> Decimal:
    n = len(sorted_vals)
    if n == 0:
        return Decimal("0")
    if n == 1:
        return sorted_vals[0]
    pos = prob * Decimal(n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (pos - Decimal(lo)) * (sorted_vals[hi] - sorted_vals[lo])


class NoduleFeatureNormService:
    """Computes shift-invariant IQR-midpoint anchored normalization with epoch snapshots."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._epoch_id = 0
        self._fencing_token = 0
        self._global_profile = self._empty_profile("__global__", 0)
        self._bank_profiles: dict[str, BankNormProfile] = {}

    @property
    def config(self) -> NormConfig:
        return self._config

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def fencing_token(self) -> int:
        return self._fencing_token

    def _empty_profile(self, bank_id: str, epoch_id: int) -> BankNormProfile:
        zero = Decimal("0")
        stats = tuple(
            FeatureAnchorStats(name, zero, zero, zero, zero, Decimal("1"), True, 0)
            for name in FEATURE_NAMES
        )
        return BankNormProfile(bank_id, epoch_id, 0, True, stats)

    def _compute_feature_stats(
        self, feature_name: str, raw_values: Sequence[Decimal]
    ) -> FeatureAnchorStats:
        n = len(raw_values)
        if n == 0:
            z = Decimal("0")
            return FeatureAnchorStats(feature_name, z, z, z, z, Decimal("1"), True, 0)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            ordered = sorted(raw_values)
            q25 = _linear_quantile(ordered, Decimal("0.25"))
            q75 = _linear_quantile(ordered, Decimal("0.75"))
            anchor = (q25 + q75) / Decimal("2")

            shifted = [val - anchor for val in ordered]
            mean_offset = sum(shifted, Decimal("0")) / Decimal(n)
            variance = sum(((v - mean_offset) ** 2 for v in shifted), Decimal("0")) / Decimal(n)
            std_dev = variance.sqrt() if variance > Decimal("0") else Decimal("0")

            eff_scale = std_dev if std_dev >= self._config.scale_floor else (q75 - q25)
            zero_var = eff_scale < self._config.scale_floor
            final_scale = Decimal("1") if zero_var else eff_scale
            q = self._config.quant_step
            return FeatureAnchorStats(
                feature_name,
                q25.quantize(q),
                q75.quantize(q),
                anchor.quantize(q),
                mean_offset.quantize(q),
                final_scale.quantize(q),
                zero_var,
                n,
            )

    def fit_profile(
        self,
        readings: Sequence[CellReading],
        bank_id: str = "__global__",
        epoch_id: int | None = None,
    ) -> BankNormProfile:
        """Fit an IQR-midpoint anchored profile on active readings."""
        target_epoch = self._epoch_id if epoch_id is None else epoch_id
        active = [r for r in readings if (not r.is_padding and r.cell_online)]
        if not active:
            return self._empty_profile(bank_id, target_epoch)

        columns: list[list[Decimal]] = [[] for _ in FEATURE_NAMES]
        for item in active:
            for col_idx, raw_val in enumerate(item.feature_tuple()):
                columns[col_idx].append(to_exact_decimal(raw_val))

        stats = tuple(
            self._compute_feature_stats(name, columns[idx])
            for idx, name in enumerate(FEATURE_NAMES)
        )
        return BankNormProfile(bank_id, target_epoch, len(active), False, stats)

    def fit_tankhouse_snapshot(
        self, readings: Sequence[CellReading], epoch_id: int, fencing_token: int
    ) -> NormSnapshot:
        """Fit global and per-bank profiles and activate them for the epoch."""
        global_profile = self.fit_profile(readings, "__global__", epoch_id)
        grouped: dict[str, list[CellReading]] = {}
        for item in readings:
            if not item.is_padding and item.cell_online:
                grouped.setdefault(item.cell_bank, []).append(item)

        self._epoch_id = epoch_id
        self._fencing_token = fencing_token
        self._global_profile = global_profile
        self._bank_profiles = {
            bank_id: self.fit_profile(grouped[bank_id], bank_id, epoch_id)
            for bank_id in sorted(grouped)
        }
        return self.snapshot()

    def normalize_reading(
        self, reading: CellReading, profile: BankNormProfile | None = None
    ) -> NormalizedReading:
        """Normalize a single active reading using IQR-midpoint anchored scaling."""
        chosen = profile
        if chosen is None:
            bank_prof = self._bank_profiles.get(reading.cell_bank)
            chosen = bank_prof if (bank_prof and not bank_prof.empty_bank) else self._global_profile

        q = self._config.quant_step
        norm_vals: list[Decimal] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ctx.rounding = ROUND_HALF_EVEN
            for raw_val, stat in zip(reading.feature_tuple(), chosen.feature_stats):
                if chosen.empty_bank or stat.zero_variance:
                    norm_vals.append(Decimal("0").quantize(q))
                else:
                    centered = (to_exact_decimal(raw_val) - stat.iqr_midpoint) - stat.centered_mean_offset
                    norm_vals.append((centered / stat.scale).quantize(q))

            peel = to_exact_decimal(reading.peel_rate).quantize(q)
            voltage = to_exact_decimal(reading.cell_voltage_mv).quantize(q)
            density = to_exact_decimal(reading.current_density).quantize(q)

        return NormalizedReading(
            reading.reading_id,
            reading.cell_bank,
            reading.cathode_slot,
            reading.harvest_ts,
            reading.dosing_version,
            tuple(norm_vals),
            peel,
            voltage,
            density,
        )

    def normalize_batch(
        self,
        readings: Sequence[CellReading],
        use_global_profile: bool = True,
        profile_override: BankNormProfile | None = None,
    ) -> tuple[NormalizedReading, ...]:
        """Normalize a batch of active readings deterministically."""
        target = profile_override if profile_override is not None else (
            self._global_profile if use_global_profile else None
        )
        result = [
            self.normalize_reading(reading, profile=target)
            for reading in readings
            if (not reading.is_padding and reading.cell_online)
        ]
        result.sort(key=lambda item: item.canonical_key())
        return tuple(result)

    def snapshot(self) -> NormSnapshot:
        """Export current normalization state for checkpointing."""
        return NormSnapshot(
            self._epoch_id, self._fencing_token, self._global_profile, dict(self._bank_profiles)
        )

    def restore_snapshot(self, snapshot: NormSnapshot, new_fencing_token: int) -> None:
        """Atomically restore normalization state on epoch rollback with token fencing."""
        self._epoch_id = snapshot.epoch_id
        self._fencing_token = new_fencing_token
        self._global_profile = snapshot.global_profile
        self._bank_profiles = dict(snapshot.bank_profiles)
