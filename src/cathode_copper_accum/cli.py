"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .copper_parity_probe import CopperParityProbeService
from .http_api import create_http_server
from .pipeline import PipelineConfig, TankhousePipeline, load_default_config
from .tank_cycle_reconcile import run_narrative_scenario


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cathode-copper-accum",
        description="Electrolytic copper starter-sheet micro-batch gradient accumulation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run a two-epoch tankhouse demo and parity check.")
    demo_cmd.add_argument(
        "--db-path",
        default=":memory:",
        help="SQLite ledger path (defaults to in-memory).",
    )

    bench_cmd = sub.add_parser("bench", help="Run O(N) streaming tracemalloc benchmark.")
    bench_cmd.add_argument("--items", type=int, default=1200, help="Total cathode readings.")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of micro-batches.")
    bench_cmd.add_argument("--seed", type=int, default=1506, help="Deterministic RNG seed.")

    fault_cmd = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, idempotency, retraction, and fenced rollback.",
    )
    fault_cmd.add_argument(
        "--db-path",
        default=":memory:",
        help="SQLite ledger path for fault replay.",
    )

    cycle_cmd = sub.add_parser(
        "cycle-demo",
        aliases=[
            "cycle-reconcile", "reconcile", "cycle-replay",
            "cycle", "tank-cycle", "peel-reconcile",
        ],
        help="Run tank-cycle restart-resume peel parity, cohort isolation, publish-gate, and basis probe.",
    )
    cycle_cmd.add_argument(
        "--db-path",
        default=None,
        help="SQLite path for the restart simulation (defaults to a temporary file).",
    )
    cycle_cmd.add_argument("--seed", type=int, default=2611, help="Deterministic scenario seed.")

    serve_cmd = sub.add_parser("serve", help="Start the stdlib ThreadingHTTPServer API.")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    serve_cmd.add_argument(
        "--db-path",
        default=os.environ.get("TANKHOUSE_DB_PATH", ":memory:"),
        help="SQLite WAL ledger file path.",
    )
    return parser


def _pipeline_with_db(db_path: str) -> TankhousePipeline:
    base = load_default_config()
    cfg = PipelineConfig(
        db_path=db_path,
        default_dosing_version=base.default_dosing_version,
        shard_count=base.shard_count,
        base_lr=base.base_lr,
        cycle_decay=base.cycle_decay,
        rms_beta=base.rms_beta,
        max_grad_norm=base.max_grad_norm,
        quarantine_threshold=base.quarantine_threshold,
        temperature=base.temperature,
    )
    return TankhousePipeline(cfg)


def execute_command(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI subcommand and return (exit_code, json_payload_or_none)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipeline = _pipeline_with_db(args.db_path)
        try:
            payload = pipeline.run_demo_cycle()
            return (0, payload)
        finally:
            pipeline.close()

    if args.command == "bench":
        probe = CopperParityProbeService()
        report = probe.run_memory_benchmark(
            items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        return (0 if report.linear_bound_ok else 1, report.to_dict())

    if args.command == "fault-replay":
        probe = CopperParityProbeService()
        report = probe.run_fault_replay(db_path=args.db_path)
        return (0 if report.all_passed else 1, report.to_dict())

    if args.command in (
        "cycle-demo", "cycle-reconcile", "reconcile", "cycle-replay",
        "cycle", "tank-cycle", "peel-reconcile",
    ):
        report = run_narrative_scenario(db_path=args.db_path, seed=args.seed)
        return (0 if report["all_invariants_ok"] else 1, report)

    if args.command == "serve":
        pipeline = _pipeline_with_db(args.db_path)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return (0, None)

    return (2, {"error": f"unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing JSON payloads to stdout."""
    exit_code, payload = execute_command(argv)
    if payload is not None:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
