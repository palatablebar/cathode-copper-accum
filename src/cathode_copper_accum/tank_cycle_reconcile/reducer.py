"""Order-independent exact-Decimal peel-rate reduction for tank cycles.

The reduction is a two-level canonical aggregate:

* each cathode slot contributes the exact mean of its canonical observations;
* each cell (槽) contributes the unweighted mean of its slot means, so a slot
  with retries/resends never outweighs a slot with a single harvest sample.

Because every merge is a pairwise tree sum over canonical keys, chunked,
shuffled, sharded, and restart-resumed uploads that cover the same canonical
observation set always produce byte-identical ``peel_rate`` strings and digest.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Sequence

from cathode_copper_accum.cathode_tree_sum.service import balanced_tree_sum_decimals

from .contracts import (
    CD_QUANT,
    DECIMAL_PRECISION,
    PEEL_FULL_QUANT,
    PEEL_QUANT,
    SUM_QUANT,
    CellCycleSpec,
    CellPeelResult,
    CohortContamination,
    CohortGroup,
    CycleObservation,
    CyclePeelReport,
    CycleSpec,
)


def exact_decimal(value: float | int | str | Decimal) -> Decimal:
    """Convert a sensor float via its shortest repr to avoid binary drift."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        return Decimal(value)
    return Decimal(repr(float(value)))


def quantize_peel(value: Decimal, quant: Decimal = PEEL_QUANT) -> Decimal:
    return value.quantize(quant, rounding=ROUND_HALF_EVEN)


def current_band_label(mean_current: Decimal, width: Decimal) -> str:
    """Bin a mean current density into a deterministic fixed-width band label."""
    if width <= 0:
        raise ValueError("current_band_width must be positive")
    idx = int((mean_current / width).to_integral_value(rounding=ROUND_FLOOR))
    low = idx * width
    high = (idx + 1) * width
    def _fmt(d: Decimal) -> str:
        return format(d.normalize(), "f") if d == d.to_integral_value() else f"{d:.2f}"
    return f"cd-{_fmt(low)}-{_fmt(high)}"


def infer_cell_class(mean_current: Decimal, policy: object) -> str:
    """Infer new/legacy class from the observed mean current regime."""
    legacy_min = getattr(policy, "legacy_current_min", Decimal("330.0"))
    new_max = getattr(policy, "new_current_max", Decimal("275.0"))
    if mean_current >= legacy_min:
        return "legacy"
    if mean_current <= new_max:
        return "new"
    return "standard"


def _mean_of_decimals(values: Sequence[Decimal], prec: int = DECIMAL_PRECISION) -> Decimal:
    if not values:
        return Decimal("0")
    total = balanced_tree_sum_decimals(values, prec)
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        return total / Decimal(len(values))


def summarize_cell(
    cell_id: str,
    observations: Sequence[CycleObservation],
    spec_cell: CellCycleSpec | None,
    policy: object,
    empty_frame_slots: Sequence[int] = (),
) -> dict[str, object]:
    """Compute slot-balanced peel statistics for one cell."""
    slot_values: dict[int, list[Decimal]] = defaultdict(list)
    current_values: list[Decimal] = []
    peel_reading_values: list[Decimal] = []
    for obs in observations:
        reading = obs.reading
        slot_values[int(reading.cathode_slot)].append(exact_decimal(reading.peel_rate))
        current_values.append(exact_decimal(reading.current_density))
        peel_reading_values.append(exact_decimal(reading.peel_rate))

    slot_means: list[Decimal] = []
    for slot in sorted(slot_values):
        slot_means.append(_mean_of_decimals(slot_values[slot]))

    if slot_means:
        peel_full = _mean_of_decimals(slot_means)
        peel_published = quantize_peel(peel_full, getattr(policy, "peel_quant", PEEL_QUANT))
        peel_full_q = peel_full.quantize(PEEL_FULL_QUANT, rounding=ROUND_HALF_EVEN)
    else:
        peel_published = Decimal("0").quantize(getattr(policy, "peel_quant", PEEL_QUANT))
        peel_full_q = Decimal("0").quantize(PEEL_FULL_QUANT)

    mean_current = _mean_of_decimals(current_values).quantize(CD_QUANT, rounding=ROUND_HALF_EVEN)
    sum_peel = balanced_tree_sum_decimals(peel_reading_values, DECIMAL_PRECISION).quantize(
        SUM_QUANT, rounding=ROUND_HALF_EVEN
    )

    declared_empty = {int(s) for s in (spec_cell.empty_slots if spec_cell else ())}
    frame_empty = {int(s) for s in empty_frame_slots}
    empty_slots = declared_empty | frame_empty

    expected = {int(s) for s in (spec_cell.expected_slots if spec_cell else ())}
    observed_slots = set(slot_values)
    missing = sorted(expected - observed_slots)

    complete = bool(observations) and not missing

    explicit_band = spec_cell.current_band if spec_cell else None
    band = explicit_band or current_band_label(
        mean_current, getattr(policy, "current_band_width", Decimal("20"))
    )
    explicit_class = spec_cell.normalized_class() if spec_cell is not None and spec_cell.cell_class else None
    cell_class = explicit_class or infer_cell_class(
        mean_current, policy
    )
    dosing = (spec_cell.dosing_version if spec_cell is not None and spec_cell.dosing_version else None)

    return {
        "cell_id": cell_id,
        "cell_class": cell_class,
        "dosing_version": dosing,
        "band": band,
        "mean_current": mean_current,
        "slot_count": len(slot_values),
        "observation_count": len(observations),
        "empty_slot_count": len(empty_slots),
        "missing_slots": missing,
        "complete": complete,
        "sum_peel_rate": sum_peel,
        "peel_rate": peel_published,
        "peel_rate_full": peel_full_q,
        "registered": spec_cell is not None,
    }


def compute_naive_mixed_peel(
    observations_by_cell: Mapping[str, Sequence[CycleObservation]],
) -> Decimal:
    """Counterfactual: one pooled slot-balanced rate ignoring cell boundaries.

    This is the "old and new tanks computed together" number that the cohort
    gate is designed to avoid.  It pools slot means across every cell exactly as
    a single global reduction would.
    """
    all_slot_means: list[Decimal] = []
    for observations in observations_by_cell.values():
        per_slot: dict[int, list[Decimal]] = defaultdict(list)
        for obs in observations:
            per_slot[int(obs.reading.cathode_slot)].append(exact_decimal(obs.reading.peel_rate))
        for values in per_slot.values():
            all_slot_means.append(_mean_of_decimals(values))
    if not all_slot_means:
        return Decimal("0").quantize(PEEL_QUANT)
    return quantize_peel(_mean_of_decimals(all_slot_means))


def build_cell_results(
    spec: CycleSpec,
    observations_by_cell: Mapping[str, Sequence[CycleObservation]],
    empty_frame_slots: Mapping[str, Sequence[int]],
    policy: object,
    cohort_assignment: Mapping[str, CohortGroup] | None = None,
) -> tuple[CellPeelResult, ...]:
    """Build canonical per-cell peel results, attaching cohort basis when given."""
    spec_by_id = {cell.cell_id: cell for cell in spec.cells}
    all_cell_ids = sorted(set(spec_by_id) | set(observations_by_cell))
    results: list[CellPeelResult] = []
    for cell_id in all_cell_ids:
        summary = summarize_cell(
            cell_id,
            list(observations_by_cell.get(cell_id, ())),
            spec_by_id.get(cell_id),
            policy,
            empty_frame_slots.get(cell_id, ()),
        )
        group = cohort_assignment.get(cell_id) if cohort_assignment else None
        dosing_version = summary["dosing_version"] or spec.dosing_version
        results.append(
            CellPeelResult(
                cell_id=cell_id,
                cell_class=str(summary["cell_class"]),
                dosing_version=str(dosing_version),
                registered=bool(summary["registered"]),
                slot_count=int(summary["slot_count"]),
                observation_count=int(summary["observation_count"]),
                empty_slot_count=int(summary["empty_slot_count"]),
                missing_slots=tuple(summary["missing_slots"]),
                complete=bool(summary["complete"]),
                sum_peel_rate=str(summary["sum_peel_rate"]),
                peel_rate=str(summary["peel_rate"]),
                peel_rate_full=str(summary["peel_rate_full"]),
                mean_current_density=str(summary["mean_current"]),
                cohort_id=None if group is None else group.cohort_id,
                cohort_reason=None if group is None else group.reason_code,
                basis=() if group is None else group.basis,
            )
        )
    return tuple(results)


def build_contamination(
    results: Sequence[CellPeelResult],
    naive_mixed_peel: Decimal,
    protected_cohorts: Mapping[str, CohortGroup] | None = None,
) -> tuple[CohortContamination, ...]:
    """Quantify the bias a naive all-cell merge would have caused per cell."""
    out: list[CohortContamination] = []
    naive_str = str(quantize_peel(naive_mixed_peel))
    for result in results:
        isolated = Decimal(result.peel_rate)
        delta = quantize_peel(isolated - Decimal(naive_str))
        group = protected_cohorts.get(result.cell_id) if protected_cohorts else None
        protected_by = group.cohort_id if group is not None else "isolated_per_cell_reduction"
        out.append(
            CohortContamination(
                cell_id=result.cell_id,
                cell_class=result.cell_class,
                isolated_peel_rate=result.peel_rate,
                naive_mixed_peel_rate=naive_str,
                drift_delta=str(delta),
                protected_by=protected_by,
            )
        )
    return tuple(out)


def compute_report_digest(
    cycle_id: str,
    results: Sequence[CellPeelResult],
    audit_counts: Mapping[str, int] | None = None,
) -> str:
    """Stable SHA-256 over the canonical per-cell metric payload.

    Audit bookkeeping labels are intentionally excluded: resumed and one-shot
    paths may label a repeated key differently while the canonical metric set is
    identical.
    """
    payload = {
        "cycle_id": cycle_id,
        "cells": [
            {
                "cell_id": r.cell_id,
                "cell_class": r.cell_class,
                "dosing_version": r.dosing_version,
                "slot_count": r.slot_count,
                "observation_count": r.observation_count,
                "peel_rate": r.peel_rate,
                "peel_rate_full": r.peel_rate_full,
                "mean_current_density": r.mean_current_density,
                "cohort_id": r.cohort_id,
            }
            for r in sorted(results, key=lambda r: r.cell_id)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_report(
    spec: CycleSpec,
    results: Sequence[CellPeelResult],
    contamination: Sequence[CohortContamination],
    audit_counts: Mapping[str, int],
    *,
    status: str,
    settled_at: float | None,
) -> CyclePeelReport:
    return CyclePeelReport(
        cycle_id=spec.cycle_id,
        status=status,
        window_start_ts=spec.window_start_ts,
        window_end_ts=spec.window_end_ts,
        dosing_version=spec.dosing_version,
        cells=tuple(sorted(results, key=lambda r: r.cell_id)),
        contamination=tuple(contamination),
        audit_counts=dict(sorted(audit_counts.items())),
        report_digest=compute_report_digest(spec.cycle_id, results),
        settled_at=settled_at,
    )
