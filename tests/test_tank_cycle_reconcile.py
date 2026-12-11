"""Tests for tank-cycle (槽次) peel-rate reconciliation.

Covers the incident acceptance criteria:

* interrupted restart-resume and out-of-order/chunked/sharded uploads produce
  byte-identical peel rates and digests versus the one-shot whole-tank report;
* high-current legacy tanks, empty slots, overdue samples, and corrupt frames
  posted concurrently never bias new-tank results;
* the ledger keeps the previous settled result until a cycle is complete;
* load-aware cohort grouping only joins homogeneous tanks and every settlement
  carries a persisted, machine- and human-readable basis;
* HTTP dispatch and the ``cycle-demo`` CLI expose the workflow.
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cathode_copper_accum.cli import execute_command
from cathode_copper_accum.http_api import TankhouseHTTPDispatcher
from cathode_copper_accum.pipeline import PipelineConfig, TankhousePipeline
from cathode_copper_accum.tank_cycle_reconcile import (
    CELL_CLASS_LEGACY,
    CELL_CLASS_NEW,
    CycleConflictError,
    CycleIncompleteError,
    CycleNotFoundError,
    CycleSpec,
    CellCycleSpec,
    TankCycleReconcileService,
    plan_grouping,
    run_narrative_scenario,
)
from cathode_copper_accum.tank_cycle_reconcile.planner import build_cell_profiles


WINDOW_START = 1_700_200_000.0
WINDOW_END = WINDOW_START + 21_600.0


def row(
    reading_id: str,
    cell: str,
    slot: int,
    peel: float,
    cd: float = 295.0,
    *,
    ts: float | None = None,
    klass: str = "standard",
    is_padding: bool = False,
    online: bool = True,
    voltage: float = 290.0,
    **extra: object,
) -> dict:
    data = {
        "reading_id": reading_id,
        "cell_bank": cell,
        "cell_id": cell,
        "cell_class": klass,
        "cathode_slot": slot,
        "harvest_ts": WINDOW_START + 600.0 + slot * 480.0 if ts is None else ts,
        "current_density": cd,
        "cu_conc_gl": 45.0,
        "h2so4_conc_gl": 175.0,
        "additive_ratio": 0.85,
        "cell_voltage_mv": voltage,
        "peel_rate": peel,
        "is_padding": is_padding,
        "cell_online": online,
        "dosing_version": "dose-v1.0",
    }
    data.update(extra)
    return data


def mixed_spec() -> CycleSpec:
    return CycleSpec(
        cycle_id="TC-TEST-MIX",
        window_start_ts=WINDOW_START,
        window_end_ts=WINDOW_END,
        dosing_version="dose-v1.0",
        cells=(
            CellCycleSpec("T-NEW-A", CELL_CLASS_NEW, expected_slots=(1, 2, 3)),
            CellCycleSpec("T-NEW-B", CELL_CLASS_NEW, expected_slots=(1, 2)),
            CellCycleSpec(
                "T-OLD-A", CELL_CLASS_LEGACY, expected_slots=(1, 2, 3), empty_slots=(9,)
            ),
            CellCycleSpec("T-STD", "standard", expected_slots=(1,)),
        ),
    )


def mixed_rows() -> list[dict]:
    rows = [
        row("NA-1", "T-NEW-A", 1, 0.08, 264.0, klass=CELL_CLASS_NEW, voltage=280.0),
        row("NA-2", "T-NEW-A", 2, 0.09, 266.0, klass=CELL_CLASS_NEW, voltage=281.0),
        row("NA-3", "T-NEW-A", 3, 0.10, 268.0, klass=CELL_CLASS_NEW, voltage=282.0),
        row("NB-1", "T-NEW-B", 1, 0.11, 272.0, klass=CELL_CLASS_NEW, voltage=283.0),
        row("NB-2", "T-NEW-B", 2, 0.13, 274.0, klass=CELL_CLASS_NEW, voltage=284.0),
        row("STD-1", "T-STD", 1, 0.16, 296.0, klass="standard", voltage=291.0),
        row("OA-1", "T-OLD-A", 1, 0.30, 348.0, klass=CELL_CLASS_LEGACY, voltage=330.0),
        row("OA-2", "T-OLD-A", 2, 0.32, 350.0, klass=CELL_CLASS_LEGACY, voltage=332.0),
        row("OA-3", "T-OLD-A", 3, 0.34, 352.0, klass=CELL_CLASS_LEGACY, voltage=334.0),
        # empty hanger frame for the declared empty slot 9
        row("OA-EMPTY9", "T-OLD-A", 9, 0.0, 350.0, klass=CELL_CLASS_LEGACY,
            is_padding=True),
        # offline frame on an undeclared slot
        row("OA-OFF7", "T-OLD-A", 7, 0.0, 350.0, klass=CELL_CLASS_LEGACY, online=False),
        # overdue samples from the previous window with extreme peel
        row("OA-LATE12", "T-OLD-A", 12, 0.95, 400.0, klass=CELL_CLASS_LEGACY,
            ts=WINDOW_START - 7200.0),
        row("NA-LATE9", "T-NEW-A", 9, 0.70, 390.0, klass=CELL_CLASS_NEW,
            ts=WINDOW_START - 3600.0),
        # corrupt / sentinel / future rows
        row("BAD-NAN", "T-STD", 2, 0.2, float("nan"), klass="standard"),
        row("BAD-SENT", "T-NEW-B", 9, -9999.0, 274.0, klass=CELL_CLASS_NEW),
        row("BAD-FUT", "T-NEW-A", 8, 0.1, 266.0, klass=CELL_CLASS_NEW,
            ts=WINDOW_END + 1000.0),
    ]
    return rows


class TestCycleParity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "cycles.sqlite3")
        self.spec = mixed_spec()
        self.rows = mixed_rows()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _whole_reference(self, service: TankCycleReconcileService | None = None):
        svc = service or TankCycleReconcileService(":memory:")
        try:
            return svc.compute_whole_report(self.spec, self.rows, load_factor=0.92, now=1000.0)
        finally:
            if service is None:
                svc.close()

    def test_chunked_shuffled_in_memory_matches_whole_report_exactly(self) -> None:
        ref = self._whole_reference()
        self.assertTrue(ref.settled and ref.report is not None)
        rng = random.Random(42)
        shuffled = list(self.rows)
        rng.shuffle(shuffled)
        chunks = [shuffled[i::4] for i in range(4)]

        svc = TankCycleReconcileService(":memory:")
        try:
            svc.register_cycle(self.spec)
            for idx, chunk in enumerate(chunks):
                receipt = svc.upload(
                    self.spec.cycle_id, chunk, upload_key=f"chunk-{idx}", chunk_seq=idx
                )
                self.assertFalse(receipt.replayed)
            settled = svc.finalize(self.spec.cycle_id, load_factor=0.92, now=1000.0)
            self.assertTrue(settled.settled)
            assert settled.report is not None and ref.report is not None
            self.assertEqual(settled.report.report_digest, ref.report.report_digest)
            self.assertEqual(settled.report.peel_map(), ref.report.peel_map())
            for cell_id, expected in ref.report.peel_map().items():
                self.assertEqual(settled.report.cell(cell_id).peel_rate, expected)
        finally:
            svc.close()

    def test_restart_resume_out_of_order_and_replay_match_whole_report(self) -> None:
        ref = self._whole_reference()
        assert ref.report is not None

        chunks = [self.rows[i::3] for i in range(3)]
        svc_a = TankCycleReconcileService(self.db_path)
        try:
            svc_a.register_cycle(self.spec)
            svc_a.upload(self.spec.cycle_id, chunks[0], upload_key="up-0", chunk_seq=0)
            svc_a.upload(self.spec.cycle_id, chunks[1], upload_key="up-1", chunk_seq=1)
            status_a = svc_a.status(self.spec.cycle_id)
            self.assertFalse(status_a.complete)
        finally:
            svc_a.close()

        # Simulate night-shift restart: brand-new service over the same WAL file.
        svc_b = TankCycleReconcileService(self.db_path)
        try:
            resumed = svc_b.resume(self.spec.cycle_id)
            self.assertEqual(resumed.revision, 2)
            # Re-deliver chunk 0 with the same idempotency key.
            replay = svc_b.upload(
                self.spec.cycle_id, chunks[0], upload_key="up-0", chunk_seq=0
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.applied_count, 0)
            # Remaining chunk arrives out of order.
            svc_b.upload(self.spec.cycle_id, chunks[2], upload_key="up-2", chunk_seq=2)
            settled = svc_b.finalize(self.spec.cycle_id, load_factor=0.92, now=1000.0)
            self.assertTrue(settled.settled)
            assert settled.report is not None
            self.assertEqual(settled.report.report_digest, ref.report.report_digest)
            self.assertEqual(settled.report.peel_map(), ref.report.peel_map())
            # The restarted process also persisted the decision basis.
            row = svc_b.store.get_spec_row(self.spec.cycle_id)
            self.assertIsNotNone(row)
            decision_json = json.loads(str(row["decision_json"]))
            self.assertTrue(decision_json["rationale"])
            self.assertTrue(all(g["basis"] for g in decision_json["groups"]))
        finally:
            svc_b.close()

    def test_slot_balanced_mean_is_partition_invariant(self) -> None:
        spec = CycleSpec(
            cycle_id="TC-SLOT", window_start_ts=WINDOW_START, window_end_ts=WINDOW_END,
            cells=(CellCycleSpec("T1", CELL_CLASS_NEW, expected_slots=(1, 2)),),
        )
        rows = [
            row("A1", "T1", 1, 0.10, 265.0, klass=CELL_CLASS_NEW),
            row("A1B", "T1", 1, 0.20, 267.0, klass=CELL_CLASS_NEW),  # second sample slot 1
            row("A2", "T1", 2, 0.25, 269.0, klass=CELL_CLASS_NEW),
        ]
        ref = TankCycleReconcileService(":memory:")
        try:
            whole = ref.compute_whole_report(spec, rows, load_factor=0.0)
            assert whole.report is not None
            # slot1 mean 0.15, slot2 0.25 -> cell mean 0.20
            self.assertEqual(whole.report.cell("T1").peel_rate, "0.200000")
            self.assertEqual(whole.report.cell("T1").observation_count, 3)
        finally:
            ref.close()

        svc = TankCycleReconcileService(":memory:")
        try:
            svc.register_cycle(spec)
            for idx, one in enumerate(rows):
                svc.upload(spec.cycle_id, [one], upload_key=f"s{idx}", chunk_seq=idx)
            settled = svc.finalize(spec.cycle_id, load_factor=0.0)
            assert settled.report is not None
            self.assertEqual(settled.report.report_digest, whole.report.report_digest)
        finally:
            svc.close()

    def test_concurrent_threaded_posting_matches_sequential_whole_report(self) -> None:
        ref = self._whole_reference()
        assert ref.report is not None
        svc = TankCycleReconcileService(self.db_path)
        try:
            svc.register_cycle(self.spec)
            rng = random.Random(7)
            shuffled = list(self.rows)
            rng.shuffle(shuffled)
            shards = [shuffled[i::8] for i in range(8)]

            def post(idx: int, shard: list[dict]) -> bool:
                receipt = svc.upload(
                    self.spec.cycle_id, shard,
                    upload_key=f"conc-{idx}", chunk_seq=idx,
                )
                return receipt.applied_count >= 0

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda args: post(*args), enumerate(shards)))
            self.assertEqual(len(results), 8)
            settled = svc.finalize(self.spec.cycle_id, load_factor=0.9)
            assert settled.report is not None
            self.assertEqual(settled.report.report_digest, ref.report.report_digest)
            self.assertEqual(settled.report.peel_map(), ref.report.peel_map())
        finally:
            svc.close()


class TestPublishGateAndIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "gate.sqlite3")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ledger_serves_previous_cycle_until_current_settles(self) -> None:
        prev_spec = CycleSpec(
            cycle_id="TC-PREV", window_start_ts=WINDOW_START - 86_400,
            window_end_ts=WINDOW_START - 86_400 + 21_600,
            cells=(CellCycleSpec("T-NEW-A", CELL_CLASS_NEW, expected_slots=(1,)),),
        )
        prev_rows = [row("P1", "T-NEW-A", 1, 0.05, 260.0, klass=CELL_CLASS_NEW,
                         ts=WINDOW_START - 86_400 + 1000.0)]
        svc = TankCycleReconcileService(self.db_path)
        try:
            svc.register_cycle(prev_spec)
            svc.upload(prev_spec.cycle_id, prev_rows, upload_key="prev-up")
            prev = svc.finalize(prev_spec.cycle_id, load_factor=0.1)
            self.assertEqual(prev.report.peel_map()["T-NEW-A"], "0.050000")

            cur_spec = CycleSpec(
                cycle_id="TC-CUR", window_start_ts=WINDOW_START, window_end_ts=WINDOW_END,
                cells=(CellCycleSpec("T-NEW-A", CELL_CLASS_NEW, expected_slots=(1, 2)),),
            )
            svc.register_cycle(cur_spec)
            svc.upload(cur_spec.cycle_id, [row("C1", "T-NEW-A", 1, 0.20, 268.0,
                                               klass=CELL_CLASS_NEW)], upload_key="cur-1")
            status = svc.status(cur_spec.cycle_id)
            self.assertFalse(status.complete)
            book = status.ledger_peel["T-NEW-A"]
            self.assertEqual(book["source"], "previous_cycle")
            self.assertEqual(book["peel_rate"], "0.050000")
            self.assertEqual(book["cycle_id"], "TC-PREV")

            incomplete = svc.finalize(cur_spec.cycle_id)
            self.assertFalse(incomplete.settled)
            self.assertEqual(incomplete.missing["T-NEW-A"], [2])
            self.assertEqual(incomplete.ledger_peel["T-NEW-A"]["peel_rate"], "0.050000")
            with self.assertRaises(CycleIncompleteError):
                svc.finalize(cur_spec.cycle_id, strict=True)

            svc.upload(cur_spec.cycle_id, [row("C2", "T-NEW-A", 2, 0.30, 270.0,
                                               klass=CELL_CLASS_NEW)], upload_key="cur-2")
            settled = svc.finalize(cur_spec.cycle_id, load_factor=0.9)
            self.assertTrue(settled.settled)
            # slot means 0.20 / 0.30 -> 0.25
            self.assertEqual(settled.report.peel_map()["T-NEW-A"], "0.250000")
            self.assertEqual(settled.ledger_peel["T-NEW-A"]["source"], "current_cycle")
        finally:
            svc.close()

    def test_empty_overdue_and_junk_do_not_bias_new_cells(self) -> None:
        spec = mixed_spec()
        svc = TankCycleReconcileService(":memory:")
        try:
            settlement = svc.compute_whole_report(spec, mixed_rows(), load_factor=0.92)
            assert settlement.report is not None
            audit = settlement.report.audit_counts
            self.assertGreaterEqual(audit.get("overdue_sample", 0), 2)
            self.assertEqual(audit.get("padding_mask"), 1)  # OA-EMPTY9 only
            self.assertEqual(audit.get("cell_offline"), 1)
            self.assertEqual(audit.get("non_finite_metric"), 1)
            self.assertEqual(audit.get("sentinel_metric"), 1)
            self.assertEqual(audit.get("future_harvest_cutoff"), 1)

            old = settlement.report.cell("T-OLD-A")
            self.assertEqual(old.slot_count, 3)  # slots 1-3 only
            self.assertEqual(old.observation_count, 3)
            self.assertGreaterEqual(old.empty_slot_count, 1)
            new_a = settlement.report.cell("T-NEW-A")
            self.assertEqual(new_a.slot_count, 3)
            self.assertEqual(new_a.observation_count, 3)

            # New-cell rate equals a new-only isolated computation.
            new_spec = CycleSpec(
                cycle_id="TC-NEW-ONLY", window_start_ts=WINDOW_START, window_end_ts=WINDOW_END,
                cells=tuple(c for c in spec.cells if c.cell_class == CELL_CLASS_NEW),
            )
            new_rows = [r for r in mixed_rows() if r.get("cell_class") == CELL_CLASS_NEW]
            isolated = svc.compute_whole_report(new_spec, new_rows, load_factor=0.92)
            assert isolated.report is not None
            for cid in ("T-NEW-A", "T-NEW-B"):
                self.assertEqual(
                    settlement.report.cell(cid).peel_rate,
                    isolated.report.cell(cid).peel_rate,
                )

            # The naive all-tank pool would shift the new cells; the audit
            # records the exact avoided drift as the grouping basis evidence.
            cont = {c.cell_id: c for c in settlement.report.contamination}
            self.assertNotEqual(cont["T-NEW-A"].isolated_peel_rate,
                                cont["T-NEW-A"].naive_mixed_peel_rate)
            self.assertNotEqual(cont["T-NEW-A"].drift_delta, "0.000000")
        finally:
            svc.close()

    def test_unknown_cycle_and_conflicting_registration(self) -> None:
        svc = TankCycleReconcileService(":memory:")
        try:
            with self.assertRaises(CycleNotFoundError):
                svc.status("does-not-exist")
            spec = mixed_spec()
            svc.register_cycle(spec)
            # Idempotent re-registration with identical spec.
            svc.register_cycle(CycleSpec.from_dict(spec.to_dict()))
            with self.assertRaises(CycleConflictError):
                svc.register_cycle(CycleSpec(
                    cycle_id=spec.cycle_id,
                    window_start_ts=spec.window_start_ts,
                    window_end_ts=spec.window_end_ts + 10,
                    cells=spec.cells,
                ))
        finally:
            svc.close()


class TestCohortPlanner(unittest.TestCase):
    def _profiles(self):
        spec = mixed_spec()
        svc = TankCycleReconcileService(":memory:")
        try:
            processed = svc._process_items(spec, mixed_rows())
            by_cell: dict = {}
            for obs in processed.observations.values():
                by_cell.setdefault(obs.cell_id, []).append(obs)
            return build_cell_profiles(spec, by_cell, svc.policy)
        finally:
            svc.close()

    def test_low_load_keeps_every_cell_independent(self) -> None:
        decision = plan_grouping(self._profiles(), load_factor=0.1, cycle_id="C")
        self.assertFalse(decision.merge_enabled)
        self.assertEqual(len(decision.groups), 4)
        self.assertTrue(all(not g.joint_compute for g in decision.groups))
        self.assertTrue(all(g.basis for g in decision.groups))

    def test_full_load_groups_only_homogeneous_cells_and_records_separation(self) -> None:
        decision = plan_grouping(self._profiles(), load_factor=0.95, cycle_id="C")
        self.assertTrue(decision.merge_enabled)
        by_cell = {cid: g for g in decision.groups for cid in g.cell_ids}
        new_group = by_cell["T-NEW-A"]
        self.assertEqual(set(new_group.cell_ids), {"T-NEW-A", "T-NEW-B"})
        self.assertEqual(new_group.cell_class, CELL_CLASS_NEW)
        self.assertTrue(new_group.joint_compute)
        old_group = by_cell["T-OLD-A"]
        self.assertEqual(old_group.cell_class, CELL_CLASS_LEGACY)
        self.assertNotIn("T-NEW-A", old_group.cell_ids)
        # Every group is fully evidenced and class-homogeneous.
        for group in decision.groups:
            self.assertTrue(all(f.compatible for f in group.basis))
        profile_class = {p.cell_id: p.cell_class for p in self._profiles()}
        for group in decision.groups:
            self.assertEqual(
                {profile_class[cid] for cid in group.cell_ids}, {group.cell_class}
            )
        pair = {(s["cell_a"], s["cell_b"]): s for s in decision.separations}
        self.assertIn(("T-NEW-A", "T-OLD-A"), pair)
        self.assertEqual(pair[("T-NEW-A", "T-OLD-A")]["reason_code"], "cell_class_mismatch")
        self.assertIn("强制分开", decision.rationale)
        # Deterministic digest.
        again = plan_grouping(self._profiles(), load_factor=0.95, cycle_id="C")
        self.assertEqual(again.decision_digest, decision.decision_digest)

    def test_load_derived_from_pending_over_capacity(self) -> None:
        decision = plan_grouping(
            self._profiles(), pending_count=16, compute_capacity=10, cycle_id="C",
        )
        self.assertAlmostEqual(decision.load_factor, 1.0)
        self.assertTrue(decision.merge_enabled)


class TestScenarioAndHttpCli(unittest.TestCase):
    def test_narrative_scenario_all_checks_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_narrative_scenario(
                db_path=Path(tmp) / "narr.sqlite3", seed=2611, cleanup=False
            )
        failed = [c["name"] for c in report["checks"] if not c["passed"]]
        self.assertEqual(failed, [], msg=json.dumps(report["checks"], ensure_ascii=False, indent=2))
        self.assertTrue(report["all_invariants_ok"])

    def test_http_cycle_endpoints_and_cli_cycle_demo(self) -> None:
        pipeline = TankhousePipeline(PipelineConfig(db_path=":memory:"))
        dispatcher = TankhouseHTTPDispatcher(pipeline)
        try:
            code, routes = dispatcher.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/cycles/parity", paths)
            self.assertIn("/api/v1/cycles/{cycle_id}/finalize", paths)

            code, parity = dispatcher.dispatch("POST", "/api/v1/cycles/parity", b"{}")
            self.assertEqual(code, 200)
            self.assertTrue(parity["all_invariants_ok"],
                            msg=json.dumps(parity["checks"], ensure_ascii=False)[:2000])

            spec = {
                "cycle_id": "HTTP-C1", "window_start_ts": 1000.0, "window_end_ts": 2000.0,
                "cells": [{"cell_id": "H1", "cell_class": "new", "expected_slots": [1]}],
            }
            code, registered = dispatcher.dispatch(
                "POST", "/api/v1/cycles/register", json.dumps(spec).encode()
            )
            self.assertEqual(code, 200)
            self.assertEqual(registered["cycle_id"], "HTTP-C1")
            reading = row("H1-R1", "H1", 1, 0.12, 268.0, klass=CELL_CLASS_NEW,
                          ts=1100.0)
            code, receipt = dispatcher.dispatch(
                "POST", "/api/v1/cycles/upload",
                json.dumps({"cycle_id": "HTTP-C1", "upload_key": "h-u1",
                            "readings": [reading]}).encode(),
            )
            self.assertEqual(code, 200)
            self.assertEqual(receipt["applied_count"], 1)
            code, settled = dispatcher.dispatch(
                "POST", "/api/v1/cycles/HTTP-C1/finalize",
                json.dumps({"load_factor": 0.9}).encode(),
            )
            self.assertEqual(code, 200)
            self.assertTrue(settled["settled"])
            self.assertEqual(settled["report"]["cells"][0]["peel_rate"], "0.120000")
            self.assertTrue(settled["decision"]["rationale"])

            code, missing = dispatcher.dispatch("GET", "/api/v1/cycles/NO-SUCH")
            self.assertEqual(code, 404)

            # Descriptive path alias routes to the same cycle handler.
            code, missing_alias = dispatcher.dispatch("GET", "/api/v1/tank-cycles/NO-SUCH")
            self.assertEqual(code, 404)
        finally:
            pipeline.close()

        # CLI aliases resolve to the same narrative probe.
        from cathode_copper_accum.cli import build_parser

        parsed_args = build_parser().parse_args(["reconcile", "--seed", "7"])
        self.assertEqual(parsed_args.command, "reconcile")

        rc, payload = execute_command(["cycle-demo", "--seed", "2611"])
        self.assertEqual(rc, 0)
        assert payload is not None
        self.assertTrue(payload["all_invariants_ok"])

        rc_alias, payload_alias = execute_command(["cycle-reconcile", "--seed", "7"])
        self.assertEqual(rc_alias, 0)
        assert payload_alias is not None
        self.assertTrue(payload_alias["all_invariants_ok"])


if __name__ == "__main__":
    unittest.main()
