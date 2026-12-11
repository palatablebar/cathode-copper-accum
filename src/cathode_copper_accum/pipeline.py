"""End-to-end orchestration pipeline for tankhouse micro-batch gradient accumulation."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cathode_tree_sum import CathodeTreeSumService, ReducedBatchStats
from .cellhouse_slice import CellReading, CellhouseSliceService, SliceConfig
from .copper_parity_probe import CopperParityProbeService, generate_tankhouse_cohort
from .dendrite_drift_gate import DendriteDriftGateService, DriftGateConfig, DriftSnapshot
from .nodule_feature_norm import NoduleFeatureNormService, NormConfig, NormSnapshot
from .plating_grad_accum import AccumConfig, GradSnapshot, PlatingGradAccumService
from .tank_cycle_reconcile import (
    TankCycleReconcileService,
    run_narrative_scenario,
)
from .tank_epoch_ledger import EpochConflictError, TankEpochLedgerService


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level tankhouse pipeline configuration."""

    db_path: str = ":memory:"
    default_dosing_version: str = "dose-v1.0"
    shard_count: int = 3
    base_lr: Decimal = Decimal("0.04")
    cycle_decay: Decimal = Decimal("0.05")
    rms_beta: Decimal = Decimal("0.9")
    max_grad_norm: Decimal = Decimal("5.0")
    quarantine_threshold: Decimal = Decimal("2.8")
    temperature: Decimal = Decimal("1.25")


def load_default_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load default pipeline configuration from config/defaults.json if available."""
    candidate = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if not candidate.exists():
        return PipelineConfig()
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    th, grad, drift = raw.get("tankhouse", {}), raw.get("gradient", {}), raw.get("drift_gate", {})
    return PipelineConfig(
        default_dosing_version=str(th.get("default_dosing_version", "dose-v1.0")),
        shard_count=int(th.get("max_shard_count", 3)),
        base_lr=Decimal(str(grad.get("base_lr", "0.04"))),
        cycle_decay=Decimal(str(grad.get("cycle_decay", "0.05"))),
        rms_beta=Decimal(str(grad.get("rms_beta", "0.9"))),
        max_grad_norm=Decimal(str(grad.get("max_grad_norm", "5.0"))),
        quarantine_threshold=Decimal(str(drift.get("quarantine_threshold", "2.8"))),
        temperature=Decimal(str(drift.get("temperature", "1.25"))),
    )


class TankhousePipeline:
    """Thread-safe coordinator binding slicing, normalization, reduction, gradient, drift, and ledger."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or load_default_config()
        self._lock = threading.RLock()
        self._slicer = CellhouseSliceService(SliceConfig(shard_count=self._config.shard_count))
        self._norm = NoduleFeatureNormService(NormConfig())
        self._tree = CathodeTreeSumService()
        self._grad = PlatingGradAccumService(
            AccumConfig(
                base_lr=self._config.base_lr, cycle_decay=self._config.cycle_decay,
                rms_beta=self._config.rms_beta, max_grad_norm=self._config.max_grad_norm,
            ),
            dosing_version=self._config.default_dosing_version,
        )
        self._drift = DendriteDriftGateService(
            DriftGateConfig(
                temperature=self._config.temperature,
                quarantine_threshold=self._config.quarantine_threshold,
            ),
            dosing_version=self._config.default_dosing_version,
        )
        self._ledger = TankEpochLedgerService(self._config.db_path)
        self._cycles = TankCycleReconcileService(db_path=self._config.db_path)
        self._probe = CopperParityProbeService()
        self._bootstrap_state()

    @property
    def cycles(self) -> TankCycleReconcileService:
        """Tank-cycle (槽次) peel-rate reconciliation and cohort grouping service."""
        return self._cycles

    def _bootstrap_state(self) -> None:
        with self._lock:
            self._ledger.ensure_genesis_epoch(
                self._config.default_dosing_version,
                json.dumps(self._grad.snapshot().to_dict()),
                json.dumps(self._norm.snapshot().to_dict()),
                json.dumps(self._drift.snapshot().to_dict()),
            )
            active_epoch, token = self._ledger.get_head()
            rec = self._ledger.get_epoch(active_epoch)
            if rec is not None:
                self._norm.restore_snapshot(NormSnapshot.from_dict(json.loads(rec.norm_json)), token)
                self._grad.restore_snapshot(GradSnapshot.from_dict(json.loads(rec.weights_json)), token)
                self._drift.restore_snapshot(DriftSnapshot.from_dict(json.loads(rec.drift_json)), token)

    def close(self) -> None:
        with self._lock:
            self._cycles.close()
            self._ledger.close()

    def commit_cells(
        self,
        batch_key: str,
        readings: Sequence[CellReading | Mapping[str, object]],
        cutoff_ts: float | None = None,
        dosing_version: str | None = None,
        expected_epoch: int | None = None,
        expected_fencing_token: int | None = None,
        micro_batch_size: int = 4,
        refit_norm: bool = False,
        allow_dosing_upgrade: bool = False,
    ) -> dict[str, Any]:
        """Ingest, normalize, pairwise-reduce, stage, commit, drift-gate, and persist a batch."""
        with self._lock:
            sliced = self._slicer.ingest_batch(batch_key, readings, cutoff_ts=cutoff_ts)
            replay = self._ledger.check_batch_idempotency(batch_key, sliced.payload_hash)
            if replay is not None:
                return {
                    "batch_key": replay.batch_key, "epoch_id": replay.epoch_id,
                    "fencing_token": replay.fencing_token, "replayed": True,
                    "active_count": sliced.active_count, "rejected_count": sliced.rejected_count,
                    "grad_digest": replay.grad_digest, "params": self._grad.params.to_dict(),
                    "quarantined_banks": list(self._drift.quarantined_banks),
                }

            cur_ep, cur_tok = self._ledger.get_head()
            exp_ep = cur_ep if expected_epoch is None else expected_epoch
            exp_tok = cur_tok if expected_fencing_token is None else expected_fencing_token
            if exp_ep != cur_ep or exp_tok != cur_tok:
                raise EpochConflictError(f"expected ({exp_ep}, {exp_tok}) != ledger ({cur_ep}, {cur_tok})")

            pre_norm, pre_grad, pre_drift = self._norm.snapshot(), self._grad.snapshot(), self._drift.snapshot()
            eff_dosing = dosing_version or self._drift.dosing_version
            try:
                if (pre_norm.global_profile.empty_bank or refit_norm) and sliced.active_readings:
                    self._norm.fit_tankhouse_snapshot(sliced.active_readings, cur_ep, cur_tok)
                reduced_parts: list[ReducedBatchStats] = []
                for idx, chunk in enumerate(self._slicer.slice_micro_batches(sliced.active_readings, max(1, micro_batch_size))):
                    norm_rows = self._norm.normalize_batch(chunk, use_global_profile=True)
                    red = self._tree.reduce_normalized_batch(norm_rows, self._grad.params.bias, self._grad.params.weights)
                    self._grad.stage_reduced_batch(f"{batch_key}#m{idx}", red, cur_ep, cur_tok)
                    reduced_parts.append(red)

                merged = self._tree.merge_reduced_batches(reduced_parts)
                commit_res = self._grad.commit_step(cur_ep, cur_tok, cur_ep + 1, eff_dosing)
                verdict = self._drift.evaluate_reduced_batch(
                    merged, eff_dosing, cur_ep, cur_tok, cur_ep + 1, allow_dosing_upgrade
                )
                receipt = self._ledger.commit_batch_epoch(
                    batch_key, sliced.payload_hash, merged.active_count, merged.grad_digest,
                    cur_ep, cur_tok, eff_dosing,
                    json.dumps(self._grad.snapshot().to_dict()),
                    json.dumps(self._norm.snapshot().to_dict()),
                    json.dumps(self._drift.snapshot().to_dict()),
                )
                if receipt.epoch_id != cur_ep + 1:
                    self._sync_epoch_id(receipt.epoch_id, receipt.fencing_token, eff_dosing)
            except Exception:
                self._norm.restore_snapshot(pre_norm, cur_tok)
                self._grad.restore_snapshot(pre_grad, cur_tok)
                self._drift.restore_snapshot(pre_drift, cur_tok)
                raise

            return {
                "batch_key": receipt.batch_key, "epoch_id": receipt.epoch_id,
                "fencing_token": receipt.fencing_token, "replayed": receipt.replayed,
                "active_count": merged.active_count, "rejected_count": sliced.rejected_count,
                "grad_digest": merged.grad_digest, "effective_lr": str(commit_res.effective_lr),
                "was_clipped": commit_res.was_clipped, "params": commit_res.updated_params.to_dict(),
                "drift_verdict": verdict.to_dict(),
            }

    def _sync_epoch_id(self, epoch_id: int, token: int, dosing_version: str) -> None:
        g_snap, d_snap = self._grad.snapshot(), self._drift.snapshot()
        self._grad.restore_snapshot(
            GradSnapshot(epoch_id, token, g_snap.cycle_index, dosing_version, g_snap.params, g_snap.rms_bias_sq, g_snap.rms_weight_sq),
            token,
        )
        self._drift.restore_snapshot(
            DriftSnapshot(epoch_id, token, dosing_version, d_snap.bank_ema, d_snap.quarantined_banks),
            token,
        )

    def retract_cell(
        self, batch_key: str, reading_key: str, reason: str = "late_assay_correction"
    ) -> dict[str, Any]:
        """Record a late-cell retraction audit entry in the WAL ledger."""
        with self._lock:
            cur_ep, _ = self._ledger.get_head()
            rec = self._ledger.record_retraction(batch_key, reading_key, cur_ep, reason)
            return {
                "retraction_id": rec.retraction_id, "batch_key": rec.batch_key,
                "reading_key": rec.reading_key, "epoch_id": rec.epoch_id,
                "reason": rec.reason, "already_retracted": rec.already_retracted,
            }

    def rollback_epoch(self, target_epoch_id: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Atomically roll back ledger, normalization, gradient accumulator, and drift gate."""
        with self._lock:
            rb = self._ledger.rollback_to_epoch(target_epoch_id, reason=reason)
            self._norm.restore_snapshot(NormSnapshot.from_dict(json.loads(rb.restored_epoch.norm_json)), rb.new_fencing_token)
            purged = self._grad.restore_snapshot(GradSnapshot.from_dict(json.loads(rb.restored_epoch.weights_json)), rb.new_fencing_token)
            self._drift.restore_snapshot(DriftSnapshot.from_dict(json.loads(rb.restored_epoch.drift_json)), rb.new_fencing_token)
            return {
                "restored_epoch_id": rb.restored_epoch.epoch_id, "previous_epoch_id": rb.previous_epoch_id,
                "new_fencing_token": rb.new_fencing_token, "rolled_back_epochs": rb.rolled_back_epochs,
                "rolled_back_batches": rb.rolled_back_batches, "purged_staged_count": purged,
                "dosing_version": rb.restored_epoch.dosing_version, "params": self._grad.params.to_dict(),
                "quarantined_banks": list(self._drift.quarantined_banks), "reason": rb.reason,
            }

    def get_ledger_state(self, recent_limit: int = 10) -> dict[str, Any]:
        """Return current ledger head, audit counts, active weights, and quarantine list."""
        with self._lock:
            s = self._ledger.summarize(recent_limit=recent_limit)
            return {
                "active_epoch_id": s.active_epoch_id, "fencing_token": s.fencing_token,
                "journal_mode": s.journal_mode, "dosing_version": self._drift.dosing_version,
                "committed_batches": s.committed_batches, "rolled_back_epochs": s.rolled_back_epochs,
                "retracted_cells": s.retracted_cells, "staged_count": self._grad.staged_count,
                "params": self._grad.params.to_dict(), "quarantined_banks": list(self._drift.quarantined_banks),
                "recent_batches": [entry.to_dict() for entry in s.recent_batches],
            }

    def run_parity_audit(
        self, readings: Sequence[CellReading | Mapping[str, object]] | None = None,
        cutoff_ts: float | None = None, seed: int = 1506,
    ) -> dict[str, Any]:
        """Run six-mode numerical parity verification across single/micro/full/shuffled/sharded/padded."""
        parsed = (
            list(self._slicer.ingest_batch("parity-in", readings, cutoff_ts=cutoff_ts).active_readings)
            if readings is not None
            else None
        )
        return self._probe.verify_six_mode_parity(parsed, self._grad.params, cutoff_ts, seed).to_dict()

    # ---- Tank-cycle (槽次) peel-rate reconciliation -----------------------

    def cycle_register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Register a tank cycle with its cell roster and slot completeness rules."""
        spec = self._cycles.register_cycle(dict(payload))
        return {"cycle_id": spec.cycle_id, "status": "collecting", "spec": spec.to_dict()}

    def cycle_upload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Upload one idempotent, resumable chunk to a tank cycle."""
        cycle_id = str(payload.get("cycle_id", "")).strip()
        upload_key = str(payload.get("upload_key", "")).strip()
        if not cycle_id:
            raise ValueError("cycle_id is required")
        if not upload_key:
            raise ValueError("upload_key is required")
        readings = payload.get("readings")
        if not isinstance(readings, list):
            raise ValueError("readings must be a list")
        receipt = self._cycles.upload(
            cycle_id,
            readings,
            upload_key=upload_key,
            batch_key=payload.get("batch_key"),
            chunk_seq=int(payload.get("chunk_seq", 0)),
        )
        return receipt.to_dict()

    def cycle_status(self, cycle_id: str) -> dict[str, Any]:
        """Return staging statistics and the ledger's current last-result view."""
        return self._cycles.status(cycle_id).to_dict()

    def cycle_plan(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Preview the load-aware cohort grouping decision and its basis."""
        cycle_id = str(payload.get("cycle_id", "")).strip()
        if not cycle_id:
            raise ValueError("cycle_id is required")
        decision = self._cycles.plan_cohorts(
            cycle_id,
            load_factor=None if payload.get("load_factor") is None else float(payload["load_factor"]),
            pending_count=None if payload.get("pending_count") is None else int(payload["pending_count"]),
            compute_capacity=None if payload.get("compute_capacity") is None else int(payload["compute_capacity"]),
        )
        return decision.to_dict()

    def cycle_finalize(self, cycle_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Finalize a complete cycle; incomplete cycles retain the previous ledger result."""
        payload = payload or {}
        settlement = self._cycles.finalize(
            cycle_id,
            load_factor=None if payload.get("load_factor") is None else float(payload["load_factor"]),
            pending_count=None if payload.get("pending_count") is None else int(payload["pending_count"]),
            compute_capacity=None if payload.get("compute_capacity") is None else int(payload["compute_capacity"]),
            strict=bool(payload.get("strict", False)),
        )
        return settlement.to_dict()

    def cycle_narrative_demo(self, seed: int = 2611) -> dict[str, Any]:
        """Run the restart/resume, concurrency, gate, and cohort-basis narrative probe."""
        return run_narrative_scenario(seed=seed)

    def run_demo_cycle(self) -> dict[str, Any]:
        """Execute a self-contained tankhouse demo with two epochs and parity audit."""
        cohort_1, cohort_2 = generate_tankhouse_cohort(18, 1506), generate_tankhouse_cohort(18, 1507)
        c1 = self.commit_cells("demo-batch-001", cohort_1, micro_batch_size=3, refit_norm=True)
        c2 = self.commit_cells("demo-batch-002", cohort_2, micro_batch_size=6)
        parity = self.run_parity_audit(cohort_2, seed=1507)
        return {
            "commit_1": c1, "commit_2": c2,
            "parity": {k: parity[k] for k in ("all_equivalent", "max_grad_abs_diff", "max_weight_abs_diff")},
            "ledger": self.get_ledger_state(recent_limit=5),
        }
