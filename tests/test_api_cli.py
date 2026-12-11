"""Unit tests for TankhousePipeline, HTTP dispatcher, ephemeral HTTP server, and CLI."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from cathode_copper_accum.cli import execute_command
from cathode_copper_accum.copper_parity_probe import generate_tankhouse_cohort
from cathode_copper_accum.http_api import TankhouseHTTPDispatcher, create_http_server
from cathode_copper_accum.pipeline import PipelineConfig, TankhousePipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = TankhousePipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = TankhouseHTTPDispatcher(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        code_h, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_epoch_id"], 0)

        code_r, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/cells/commit", paths)
        self.assertIn("/api/v1/cells/ledger", paths)
        self.assertIn("/api/v1/cells/rollback", paths)
        self.assertIn("/api/v1/cells/parity", paths)

    def test_commit_idempotent_replay_and_conflict_over_http_dispatch(self) -> None:
        rows = [r.to_dict() for r in generate_tankhouse_cohort(count=12, seed=3101)]
        body = json.dumps({"batch_key": "http-b1", "readings": rows, "micro_batch_size": 4}).encode("utf-8")
        c1, p1 = self.dispatcher.dispatch("POST", "/api/v1/cells/commit", body)
        self.assertEqual(c1, 200)
        self.assertFalse(p1["replayed"])
        self.assertEqual(p1["epoch_id"], 1)

        c2, p2 = self.dispatcher.dispatch("POST", "/api/v1/cells/commit", body)
        self.assertEqual(c2, 200)
        self.assertTrue(p2["replayed"])

        tampered = json.dumps({"batch_key": "http-b1", "readings": rows[:6]}).encode("utf-8")
        c3, _ = self.dispatcher.dispatch("POST", "/api/v1/cells/commit", tampered)
        self.assertEqual(c3, 409)

    def test_rollback_and_ledger_query_over_http_dispatch(self) -> None:
        r1 = [r.to_dict() for r in generate_tankhouse_cohort(count=9, seed=3201)]
        r2 = [
            r.to_dict()
            for r in generate_tankhouse_cohort(
                count=9, seed=3202, voltage_offset_bank="BANK-C", voltage_spike_mv=150.0
            )
        ]
        self.dispatcher.dispatch(
            "POST", "/api/v1/cells/commit", json.dumps({"batch_key": "b1", "readings": r1}).encode("utf-8")
        )
        self.dispatcher.dispatch(
            "POST", "/api/v1/cells/commit", json.dumps({"batch_key": "b2", "readings": r2}).encode("utf-8")
        )
        code_l, ledger_before = self.dispatcher.dispatch("GET", "/api/v1/cells/ledger?limit=5")
        self.assertEqual(code_l, 200)
        self.assertEqual(ledger_before["active_epoch_id"], 2)
        self.assertIn("BANK-C", ledger_before["quarantined_banks"])

        rb_body = json.dumps({"target_epoch_id": 1, "reason": "recover_spike"}).encode("utf-8")
        code_rb, rb = self.dispatcher.dispatch("POST", "/api/v1/cells/rollback", rb_body)
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["restored_epoch_id"], 1)
        self.assertEqual(rb["new_fencing_token"], 1)
        self.assertEqual(rb["quarantined_banks"], [])

    def test_parity_endpoint_and_error_handling(self) -> None:
        code_p, parity = self.dispatcher.dispatch("POST", "/api/v1/cells/parity", b'{"seed": 1506}')
        self.assertEqual(code_p, 200)
        self.assertTrue(parity["all_equivalent"])

        code_bad, _ = self.dispatcher.dispatch("POST", "/api/v1/cells/commit", b"{}")
        self.assertEqual(code_bad, 400)
        code_404, _ = self.dispatcher.dispatch("GET", "/unknown")
        self.assertEqual(code_404, 404)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        rc_demo, demo_out = execute_command(["demo"])
        self.assertEqual(rc_demo, 0)
        self.assertIsNotNone(demo_out)
        assert demo_out is not None
        self.assertTrue(demo_out["parity"]["all_equivalent"])

        rc_bench, bench_out = execute_command(["bench", "--items", "180", "--batches", "6"])
        self.assertEqual(rc_bench, 0)
        assert bench_out is not None
        self.assertTrue(bench_out["linear_bound_ok"])

        rc_fault, fault_out = execute_command(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        assert fault_out is not None
        self.assertTrue(fault_out["all_passed"])

    def test_pipeline_retract_cell_audit_record(self) -> None:
        res = self.pipeline.retract_cell("b-late", "BANK-A:1:R1", reason="late_lab_assay")
        self.assertEqual(res["batch_key"], "b-late")
        self.assertFalse(res["already_retracted"])


if __name__ == "__main__":
    unittest.main()
