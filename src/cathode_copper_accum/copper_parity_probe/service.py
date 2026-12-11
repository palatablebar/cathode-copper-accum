"""Six-mode parity verification, fault replay, and tracemalloc benchmark service."""

from __future__ import annotations

import json
import math
import random
import time
import tracemalloc
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from cathode_copper_accum.cathode_tree_sum.contracts import ReducedBatchStats
from cathode_copper_accum.cathode_tree_sum.service import CathodeTreeSumService
from cathode_copper_accum.cellhouse_slice.contracts import CellReading
from cathode_copper_accum.cellhouse_slice.service import CellhouseSliceService
from cathode_copper_accum.dendrite_drift_gate.contracts import DosingFenceError, DriftSnapshot
from cathode_copper_accum.dendrite_drift_gate.service import DendriteDriftGateService
from cathode_copper_accum.nodule_feature_norm.contracts import NormSnapshot
from cathode_copper_accum.nodule_feature_norm.service import NoduleFeatureNormService
from cathode_copper_accum.plating_grad_accum.contracts import EpochFenceError, GradSnapshot, PeelRateWeights
from cathode_copper_accum.plating_grad_accum.service import PlatingGradAccumService
from cathode_copper_accum.tank_epoch_ledger.contracts import BatchKeyConflictError, EpochConflictError
from cathode_copper_accum.tank_epoch_ledger.service import TankEpochLedgerService

from .contracts import FaultReplayReport, MemoryBenchReport, ModeParitySnapshot, SixModeParityReport


def generate_tankhouse_cohort(
    count: int = 24, seed: int = 1506, base_ts: float = 1700000000.0,
    dosing_version: str = "dose-v1.0", banks: tuple[str, ...] = ("BANK-A", "BANK-B", "BANK-C"),
    voltage_offset_bank: str | None = None, voltage_spike_mv: float = 0.0,
) -> list[CellReading]:
    """Generate deterministic electrolytic tankhouse starter-sheet readings."""
    rng = random.Random(seed)
    rows: list[CellReading] = []
    for idx in range(count):
        bank = banks[idx % len(banks)]
        cd, cu = round(295.0 + rng.uniform(-18.0, 22.0), 4), round(45.0 + rng.uniform(-3.0, 3.5), 4)
        acid, add_r = round(175.0 + rng.uniform(-10.0, 10.0), 4), round(0.85 + rng.uniform(-0.25, 0.35), 4)
        volt = round(285.0 + rng.uniform(-12.0, 16.0) + (voltage_spike_mv if bank == voltage_offset_bank else 0.0), 4)
        peel = 0.12 + 0.0018 * (cd - 295.0) - 0.014 * (cu - 45.0) + 0.0022 * (volt - 285.0) - 0.08 * (add_r - 0.85)
        rows.append(
            CellReading(
                f"R{seed}-{idx:04d}", bank, (idx // len(banks)) + 1, base_ts + float(idx * 60),
                cd, cu, acid, add_r, volt, round(max(0.01, min(0.95, peel)), 6), False, True, dosing_version,
            )
        )
    return rows


class CopperParityProbeService:
    """Executes six-mode parity checks, fault replays, and linear-memory benchmarks."""

    def __init__(self) -> None:
        self._slicer = CellhouseSliceService()
        self._tree = CathodeTreeSumService()

    def _run_mode(
        self, mode: str, chunks: Sequence[Sequence[CellReading]],
        profile_readings: Sequence[CellReading], initial_params: PeelRateWeights, cutoff_ts: float | None,
    ) -> ModeParitySnapshot:
        norm, grad, drift = NoduleFeatureNormService(), PlatingGradAccumService(initial_params=initial_params), DendriteDriftGateService()
        norm.fit_tankhouse_snapshot(profile_readings, epoch_id=0, fencing_token=0)
        reduced_parts: list[ReducedBatchStats] = []
        for idx, chunk in enumerate(chunks):
            sliced = self._slicer.ingest_batch(f"{mode}-{idx}", chunk, cutoff_ts=cutoff_ts)
            if sliced.active_count == 0:
                continue
            red = self._tree.reduce_normalized_batch(
                norm.normalize_batch(sliced.active_readings, use_global_profile=True),
                grad.params.bias, grad.params.weights,
            )
            grad.stage_reduced_batch(f"{mode}-{idx}", red, 0, 0)
            reduced_parts.append(red)
        merged = self._tree.merge_reduced_batches(reduced_parts)
        commit_res = grad.commit_step(0, 0, next_epoch_id=1)
        verdict = drift.evaluate_reduced_batch(merged, "dose-v1.0", 0, 0, next_epoch_id=1)
        return ModeParitySnapshot(
            mode, merged.active_count, merged.grad_digest, str(merged.grad_bias_sum),
            tuple(str(v) for v in merged.grad_weight_sums), str(commit_res.updated_params.bias),
            tuple(str(v) for v in commit_res.updated_params.weights),
            {rec.cell_bank: str(rec.normalized_weight) for rec in verdict.bank_records},
        )

    def verify_six_mode_parity(
        self, readings: Sequence[CellReading] | None = None,
        initial_params: PeelRateWeights | None = None, cutoff_ts: float | None = None, seed: int = 1506,
    ) -> SixModeParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, sharded, and padded modes."""
        base_rows = list(readings) if readings is not None else generate_tankhouse_cohort(24, seed)
        eff_cutoff = cutoff_ts if cutoff_ts is not None else max(r.harvest_ts for r in base_rows)
        clean = self._slicer.ingest_batch("ref", base_rows, cutoff_ts=eff_cutoff).active_readings
        params = initial_params or PeelRateWeights.zeros(5)
        rng = random.Random(seed + 77)
        shuffled = list(clean)
        rng.shuffle(shuffled)
        shards = [part.readings for part in self._slicer.shard_by_canonical_key(shuffled, 3)]
        padded = list(shuffled) + [
            CellReading("PAD-1", "BANK-A", 99, eff_cutoff - 10, 300.0, 45.0, 175.0, 0.8, 290.0, 0.2, is_padding=True),
            CellReading("OFF-1", "BANK-B", 98, eff_cutoff - 10, 305.0, 45.0, 175.0, 0.8, 290.0, 0.2, cell_online=False),
            CellReading("NAN-1", "BANK-C", 97, eff_cutoff - 10, math.nan, 45.0, 175.0, 0.8, 290.0, 0.2),
            CellReading("FUT-1", "BANK-A", 96, eff_cutoff + 3600.0, 310.0, 45.0, 175.0, 0.8, 290.0, 0.2),
        ]
        rng.shuffle(padded)
        specs = [
            ("full", [clean]), ("single", self._slicer.slice_micro_batches(clean, 1)),
            ("micro", self._slicer.slice_micro_batches(clean, 4)),
            ("shuffled", self._slicer.slice_micro_batches(shuffled, 5)),
            ("sharded", shards), ("padded", self._slicer.slice_micro_batches(padded, 6)),
        ]
        snaps = [self._run_mode(name, chunks, clean, params, eff_cutoff) for name, chunks in specs]
        ref, max_g, max_w, all_eq = snaps[0], Decimal("0"), Decimal("0"), True
        for s in snaps[1:]:
            max_g = max(max_g, abs(Decimal(s.grad_bias_sum) - Decimal(ref.grad_bias_sum)),
                        *(abs(Decimal(a) - Decimal(b)) for a, b in zip(s.grad_weight_sums, ref.grad_weight_sums)))
            max_w = max(max_w, abs(Decimal(s.updated_bias) - Decimal(ref.updated_bias)),
                        *(abs(Decimal(a) - Decimal(b)) for a, b in zip(s.updated_weights, ref.updated_weights)))
            if s.active_count != ref.active_count or s.grad_digest != ref.grad_digest or s.drift_weights != ref.drift_weights or max_g != 0 or max_w != 0:
                all_eq = False
        return SixModeParityReport(all_eq, str(max_g), str(max_w), ref.mode, tuple(snaps))

    def run_fault_replay(self, db_path: str | Path = ":memory:") -> FaultReplayReport:
        """Exercise parity, idempotency, conflict rejection, retraction, and fenced rollback."""
        parity = self.verify_six_mode_parity()
        ledger = TankEpochLedgerService(db_path)
        norm, grad, drift = NoduleFeatureNormService(), PlatingGradAccumService(), DendriteDriftGateService()
        try:
            ledger.ensure_genesis_epoch(
                "dose-v1.0", json.dumps(grad.snapshot().to_dict()),
                json.dumps(norm.snapshot().to_dict()), json.dumps(drift.snapshot().to_dict()),
            )
            s1 = self._slicer.ingest_batch("fault-b1", generate_tankhouse_cohort(12, seed=2101))
            norm.fit_tankhouse_snapshot(s1.active_readings, epoch_id=1, fencing_token=0)
            n1 = norm.normalize_batch(s1.active_readings, use_global_profile=True)
            r1 = self._tree.reduce_normalized_batch(n1, grad.params.bias, grad.params.weights)
            grad.stage_reduced_batch("fault-b1", r1, 0, 0)
            grad.commit_step(0, 0, next_epoch_id=1)
            drift.evaluate_reduced_batch(r1, "dose-v1.0", 0, 0, next_epoch_id=1)
            g1, n1j, d1j = json.dumps(grad.snapshot().to_dict()), json.dumps(norm.snapshot().to_dict()), json.dumps(drift.snapshot().to_dict())
            rec1 = ledger.commit_batch_epoch("fault-b1", s1.payload_hash, r1.active_count, r1.grad_digest, 0, 0, "dose-v1.0", g1, n1j, d1j)
            rep = ledger.commit_batch_epoch("fault-b1", s1.payload_hash, r1.active_count, r1.grad_digest, 1, 0, "dose-v1.0", g1, n1j, d1j)
            idempotent_ok = rep.replayed and rep.epoch_id == rec1.epoch_id
            conflict_rej = self._raises(
                BatchKeyConflictError,
                lambda: ledger.commit_batch_epoch("fault-b1", "tampered", r1.active_count, r1.grad_digest, 1, 0, "dose-v1.0", "{}", "{}", "{}"),
            )
            z0 = PeelRateWeights.zeros(5)
            delta = self._tree.compute_retraction_delta(n1[0], z0.bias, z0.weights)
            retract_ok = self._tree.apply_retraction(r1, delta).grad_digest == self._tree.reduce_normalized_batch(n1[1:], z0.bias, z0.weights).grad_digest

            s2 = self._slicer.ingest_batch("fault-b2", generate_tankhouse_cohort(12, 2102, voltage_offset_bank="BANK-C", voltage_spike_mv=140.0))
            r2 = self._tree.reduce_normalized_batch(norm.normalize_batch(s2.active_readings, use_global_profile=True), grad.params.bias, grad.params.weights)
            grad.stage_reduced_batch("fault-b2", r2, 1, 0)
            grad.commit_step(1, 0, next_epoch_id=2)
            drift.evaluate_reduced_batch(r2, "dose-v1.0", 1, 0, next_epoch_id=2)
            ledger.commit_batch_epoch(
                "fault-b2", s2.payload_hash, r2.active_count, r2.grad_digest, 1, 0, "dose-v1.0",
                json.dumps(grad.snapshot().to_dict()), json.dumps(norm.snapshot().to_dict()), json.dumps(drift.snapshot().to_dict()),
            )

            grad.stage_reduced_batch("inflight-b3", r2, 2, 0)
            rb = ledger.rollback_to_epoch(1, reason="dendrite_spike_recovery")
            norm.restore_snapshot(NormSnapshot.from_dict(json.loads(rb.restored_epoch.norm_json)), rb.new_fencing_token)
            purged = grad.restore_snapshot(GradSnapshot.from_dict(json.loads(rb.restored_epoch.weights_json)), rb.new_fencing_token)
            drift.restore_snapshot(DriftSnapshot.from_dict(json.loads(rb.restored_epoch.drift_json)), rb.new_fencing_token)

            stale_grad = self._raises(EpochFenceError, lambda: grad.stage_reduced_batch("late", r2, 1, 0))
            stale_drift = self._raises(DosingFenceError, lambda: drift.evaluate_reduced_batch(r2, "dose-v1.0", 1, 0))
            stale_ledger = self._raises(EpochConflictError, lambda: ledger.commit_batch_epoch("late", "h3", 1, "d3", 1, 0, "dose-v1.0", "{}", "{}", "{}"))
            q_cleared = len(drift.quarantined_banks) == 0
            passed = all([
                parity.all_equivalent, idempotent_ok, conflict_rej, retract_ok,
                rb.restored_epoch.epoch_id == 1, purged > 0, stale_grad, stale_drift, stale_ledger, q_cleared,
            ])
            return FaultReplayReport(
                passed, parity.all_equivalent, idempotent_ok, conflict_rej, retract_ok,
                rb.restored_epoch.epoch_id, rb.new_fencing_token, purged,
                stale_grad, stale_drift, stale_ledger, q_cleared,
            )
        finally:
            ledger.close()

    @staticmethod
    def _raises(exc_type: type[Exception], fn: object) -> bool:
        try:
            fn()  # type: ignore[operator]
        except exc_type:
            return True
        return False

    def run_memory_benchmark(
        self, items: int = 1200, batches: int = 12, seed: int = 1506
    ) -> MemoryBenchReport:
        """Benchmark streaming micro-batch throughput, P95 latency, and tracemalloc peak."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        per_batch = max(1, items // batches)
        total_items = per_batch * batches
        norm, grad = NoduleFeatureNormService(), PlatingGradAccumService()
        norm.fit_tankhouse_snapshot(generate_tankhouse_cohort(min(per_batch, 32), seed), 0, 0)
        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        for b_idx in range(batches):
            t0 = time.perf_counter()
            sliced = self._slicer.ingest_batch(f"bench-{b_idx}", generate_tankhouse_cohort(per_batch, seed + b_idx + 1))
            reduced = self._tree.reduce_normalized_batch(
                norm.normalize_batch(sliced.active_readings, use_global_profile=True),
                grad.params.bias, grad.params.weights,
            )
            grad.stage_reduced_batch(f"bench-{b_idx}", reduced, b_idx, 0)
            grad.commit_step(b_idx, 0, next_epoch_id=b_idx + 1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_sec = max(time.perf_counter() - t_start, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        peak_kib = peak_bytes / 1024.0
        return MemoryBenchReport(
            total_items, batches, elapsed_sec * 1000.0, total_items / elapsed_sec,
            latencies_ms[p95_idx], peak_kib, peak_bytes / float(total_items), peak_kib < 32768.0,
        )
