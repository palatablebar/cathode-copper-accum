"""Standard-library ThreadingHTTPServer API and direct handler dispatcher."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .dendrite_drift_gate import DosingFenceError
from .pipeline import TankhousePipeline
from .plating_grad_accum import EpochFenceError
from .tank_cycle_reconcile import CycleConflictError, CycleIncompleteError, CycleNotFoundError
from .tank_epoch_ledger import BatchKeyConflictError, EpochConflictError

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and ledger head probe"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/cells/commit",
        "summary": "Ingest and commit a tankhouse cathode micro-batch",
    },
    {
        "method": "GET",
        "path": "/api/v1/cells/ledger",
        "summary": "Query WAL epoch ledger head, weights, and quarantine state",
    },
    {
        "method": "POST",
        "path": "/api/v1/cells/rollback",
        "summary": "Atomically roll back ledger, normalization, gradient, and drift state",
    },
    {
        "method": "POST",
        "path": "/api/v1/cells/parity",
        "summary": "Run six-mode numerical equivalence verification",
    },
    {
        "method": "POST",
        "path": "/api/v1/cycles/register",
        "summary": "Register a tank-cycle (槽次) window with cell/slot completeness rules",
    },
    {
        "method": "POST",
        "path": "/api/v1/cycles/upload",
        "summary": "Upload one idempotent resumable/out-of-order chunk to a tank cycle",
    },
    {
        "method": "POST",
        "path": "/api/v1/cycles/plan",
        "summary": "Preview load-aware cohort grouping decision with compatibility basis",
    },
    {
        "method": "POST",
        "path": "/api/v1/cycles/parity",
        "summary": "Run restart-resume parity, isolation, publish-gate, and grouping-basis scenario",
    },
    {
        "method": "GET",
        "path": "/api/v1/cycles/{cycle_id}",
        "summary": "Cycle staging statistics and ledger last-result view",
    },
    {
        "method": "POST",
        "path": "/api/v1/cycles/{cycle_id}/finalize",
        "summary": "Settle a complete cycle and persist peel report plus cohort basis",
    },
)


class TankhouseHTTPDispatcher:
    """Stateless JSON request dispatcher testable without opening TCP sockets."""

    def __init__(self, pipeline: TankhousePipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()

        try:
            if upper == "GET" and path == "/healthz":
                state = self._pipeline.get_ledger_state(recent_limit=1)
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "cathode_copper_accum",
                        "active_epoch_id": state["active_epoch_id"],
                        "fencing_token": state["fencing_token"],
                        "journal_mode": state["journal_mode"],
                    },
                )

            if upper == "GET" and path == "/routes":
                return (int(HTTPStatus.OK), {"routes": list(ROUTES_CATALOG)})

            if upper == "GET" and path == "/api/v1/cells/ledger":
                limit_str = query.get("limit", ["10"])[0]
                limit = max(1, min(100, int(limit_str)))
                return (int(HTTPStatus.OK), self._pipeline.get_ledger_state(recent_limit=limit))

            if upper == "POST" and path == "/api/v1/cells/commit":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return (int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"})
                readings = payload.get("readings")
                if not isinstance(readings, list):
                    return (int(HTTPStatus.BAD_REQUEST), {"error": "readings must be a list"})
                result = self._pipeline.commit_cells(
                    batch_key=batch_key,
                    readings=readings,
                    cutoff_ts=payload.get("cutoff_ts"),
                    dosing_version=payload.get("dosing_version"),
                    expected_epoch=payload.get("expected_epoch"),
                    expected_fencing_token=payload.get("expected_fencing_token"),
                    micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    refit_norm=bool(payload.get("refit_norm", False)),
                    allow_dosing_upgrade=bool(payload.get("allow_dosing_upgrade", False)),
                )
                return (int(HTTPStatus.OK), result)

            if upper == "POST" and path == "/api/v1/cells/rollback":
                payload = self._decode_json(body)
                if "target_epoch_id" not in payload:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "target_epoch_id is required"},
                    )
                result = self._pipeline.rollback_epoch(
                    target_epoch_id=int(payload["target_epoch_id"]),
                    reason=str(payload.get("reason", "api_rollback")),
                )
                return (int(HTTPStatus.OK), result)

            if upper == "POST" and path == "/api/v1/cells/parity":
                payload = self._decode_json(body) if body.strip() else {}
                result = self._pipeline.run_parity_audit(
                    readings=payload.get("readings"),
                    cutoff_ts=payload.get("cutoff_ts"),
                    seed=int(payload.get("seed", 1506)),
                )
                return (int(HTTPStatus.OK), result)

            # ---- Tank-cycle (槽次) reconciliation API --------------------
            # Accept the canonical /api/v1/cycles prefix plus descriptive or
            # singular/plural aliases (/tank-cycles, /cycle, /tank-cycle).
            cycle_path = path
            for alias_prefix in (
                "/api/v1/tank-cycles",
                "/api/v1/tank-cycle",
                "/api/v1/cycle",
            ):
                if cycle_path == alias_prefix or cycle_path.startswith(alias_prefix + "/"):
                    cycle_path = "/api/v1/cycles" + cycle_path[len(alias_prefix):]
                    break
            cycle_parts = [part for part in cycle_path.split("/") if part]
            if upper == "POST" and cycle_path == "/api/v1/cycles/register":
                payload = self._decode_json(body)
                if not str(payload.get("cycle_id", "")).strip():
                    return (int(HTTPStatus.BAD_REQUEST), {"error": "cycle_id is required"})
                return (int(HTTPStatus.OK), self._pipeline.cycle_register(payload))

            if upper == "POST" and cycle_path == "/api/v1/cycles/upload":
                payload = self._decode_json(body)
                return (int(HTTPStatus.OK), self._pipeline.cycle_upload(payload))

            if upper == "POST" and cycle_path == "/api/v1/cycles/plan":
                payload = self._decode_json(body)
                return (int(HTTPStatus.OK), self._pipeline.cycle_plan(payload))

            if upper == "POST" and cycle_path == "/api/v1/cycles/parity":
                payload = self._decode_json(body) if body.strip() else {}
                return (
                    int(HTTPStatus.OK),
                    self._pipeline.cycle_narrative_demo(seed=int(payload.get("seed", 2611))),
                )

            if len(cycle_parts) == 4 and cycle_parts[:3] == ["api", "v1", "cycles"]:
                cycle_id = cycle_parts[3]
                if upper == "GET":
                    return (int(HTTPStatus.OK), self._pipeline.cycle_status(cycle_id))

            if len(cycle_parts) == 5 and cycle_parts[:3] == ["api", "v1", "cycles"] and cycle_parts[4] == "finalize":
                cycle_id = cycle_parts[3]
                if upper == "POST":
                    payload = self._decode_json(body) if body.strip() else {}
                    # Non-strict incomplete finalization is a 200 with
                    # settled=false and the previous ledger result; strict mode
                    # raises CycleIncompleteError, mapped to 409 below.
                    result = self._pipeline.cycle_finalize(cycle_id, payload)
                    return (int(HTTPStatus.OK), result)

            return (
                int(HTTPStatus.NOT_FOUND),
                {"error": f"route not found: {upper} {path}"},
            )
        except (
            BatchKeyConflictError,
            EpochConflictError,
            EpochFenceError,
            DosingFenceError,
            CycleConflictError,
            CycleIncompleteError,
        ) as exc:
            return (int(HTTPStatus.CONFLICT), {"error": str(exc)})
        except CycleNotFoundError as exc:
            return (int(HTTPStatus.NOT_FOUND), {"error": str(exc)})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return (int(HTTPStatus.BAD_REQUEST), {"error": str(exc)})

    @staticmethod
    def _decode_json(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed


def create_http_server(
    pipeline: TankhousePipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given pipeline."""
    dispatcher = TankhouseHTTPDispatcher(pipeline)

    class TankhouseRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatcher.dispatch(method, self.path, raw_body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return None

    return ThreadingHTTPServer((host, port), TankhouseRequestHandler)
