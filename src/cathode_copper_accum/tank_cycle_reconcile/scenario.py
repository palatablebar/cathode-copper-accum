"""Deterministic end-to-end narrative for the night-shift restart incident.

The scenario builds the exact failure topology from the issue:

* a previous (day) cycle already settled for every tank — the "上次结果" the
  ledger must keep while the night cycle is still collecting;
* two brand-new low-current tanks (``new``), two/three high-current legacy
  tanks (``legacy``), and one standard tank;
* empty hanger slots plus padding/offline PLC frames;
* overdue samples belonging to the previous window and corrupted/future rows;
* the night cycle split into shuffled chunks, with chunks 0-1 uploaded before a
  simulated process restart (new service instance over the same SQLite file),
  an idempotent replay of chunk 0, and remaining chunks arriving out of order;
* an eight-thread concurrent posting leg for a separate cycle;
* a finalize while a later cycle is incomplete to prove the publish gate.

Every invariant from the task statement is recorded as a named check.  The CLI
``cycle-demo`` and HTTP ``POST /api/v1/cycles/parity`` both run this probe.
"""

from __future__ import annotations

import json
import random
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

from .contracts import (
    CELL_CLASS_LEGACY,
    CELL_CLASS_NEW,
    CELL_CLASS_STANDARD,
    CycleSpec,
    CellCycleSpec,
)
from .service import TankCycleReconcileService

TASK_SEED = 2611
DAY_START = 1_700_010_000.0
NIGHT_START = DAY_START + 86_400.0
WINDOW_SECONDS = 6 * 3600.0
FIXED_NOW = NIGHT_START + WINDOW_SECONDS + 120.0

# (cell_id, class, current target A/m2, peel intercept at reference current, slope)
CELL_PROFILES: tuple[tuple[str, str, float, float, float], ...] = (
    ("TANK-N01", CELL_CLASS_NEW, 266.0, 0.080, 0.0016),
    ("TANK-N02", CELL_CLASS_NEW, 274.0, 0.085, 0.0016),
    ("TANK-S01", CELL_CLASS_STANDARD, 296.0, 0.160, 0.0018),
    ("TANK-O01", CELL_CLASS_LEGACY, 348.0, 0.300, 0.0015),
    ("TANK-O02", CELL_CLASS_LEGACY, 354.0, 0.306, 0.0015),
    ("TANK-O03", CELL_CLASS_LEGACY, 372.0, 0.330, 0.0014),
)
SLOT_COUNT = 6
EXPECTED_SLOTS = tuple(range(1, SLOT_COUNT + 1))
EMPTY_SLOTS = {
    "TANK-N01": (9,),
    "TANK-O01": (7,),
    "TANK-O03": (8,),
}


def _peel_for(klass: str, cd: float, rng: random.Random, *, shift: float = 0.0) -> float:
    if klass == CELL_CLASS_NEW:
        base = 0.082 + 0.0016 * (cd - 270.0)
    elif klass == CELL_CLASS_LEGACY:
        base = 0.305 + 0.0015 * (cd - 350.0)
    else:
        base = 0.160 + 0.0018 * (cd - 295.0)
    value = base + shift + rng.uniform(-0.004, 0.004)
    return round(max(0.01, min(0.95, value)), 6)


def _stable_cell_seed(cell_id: str) -> int:
    return sum(ord(ch) * (idx + 1) for idx, ch in enumerate(cell_id))


def _is_clean_active_row(row: dict[str, Any]) -> bool:
    """True for a finite, online, non-padding, non-sentinel in-window row."""
    if row.get("is_padding") is True or row.get("cell_online", True) is False:
        return False
    for key in ("peel_rate", "current_density", "cell_voltage_mv"):
        value = row.get(key)
        if not isinstance(value, (int, float)) or value != value:  # NaN guard
            return False
        if value in (-9999.0, -999.0, 999999.0):
            return False
    return NIGHT_START <= float(row["harvest_ts"]) <= NIGHT_START + WINDOW_SECONDS


def _make_row(
    *,
    cycle_tag: str,
    cell_id: str,
    klass: str,
    slot: int,
    ts: float,
    cd: float,
    peel: float,
    seed: int,
    is_padding: bool = False,
    cell_online: bool = True,
    reading_id: str | None = None,
    voltage: float | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed + slot * 31 + _stable_cell_seed(cell_id) % 997)
    if voltage is None:
        if klass == CELL_CLASS_LEGACY:
            voltage = round(330.0 + rng.uniform(-6.0, 8.0), 2)
        elif klass == CELL_CLASS_NEW:
            voltage = round(282.0 + rng.uniform(-4.0, 4.0), 2)
        else:
            voltage = round(290.0 + rng.uniform(-5.0, 6.0), 2)
    return {
        "reading_id": reading_id or f"{cycle_tag}-{cell_id}-S{slot}",
        "cell_bank": cell_id,
        "cell_id": cell_id,
        "cell_class": klass,
        "cathode_slot": slot,
        "harvest_ts": round(ts, 3),
        "current_density": round(cd, 2),
        "cu_conc_gl": round(45.0 + rng.uniform(-1.5, 1.5), 3),
        "h2so4_conc_gl": round(175.0 + rng.uniform(-4.0, 4.0), 3),
        "additive_ratio": round(0.85 + rng.uniform(-0.05, 0.05), 4),
        "cell_voltage_mv": voltage,
        "peel_rate": peel,
        "is_padding": is_padding,
        "cell_online": cell_online,
        "dosing_version": "dose-v1.0",
    }


def _cell_specs() -> tuple[CellCycleSpec, ...]:
    specs: list[CellCycleSpec] = []
    for cell_id, klass, target_cd, _base, _slope in CELL_PROFILES:
        specs.append(
            CellCycleSpec(
                cell_id=cell_id,
                cell_class=klass,
                expected_slots=EXPECTED_SLOTS,
                empty_slots=EMPTY_SLOTS.get(cell_id, ()),
                dosing_version="dose-v1.0",
            )
        )
    return tuple(specs)


def build_narrative_fixture(seed: int = TASK_SEED, run_tag: str | None = None) -> dict[str, Any]:
    """Build the previous/current cycle specs, raw rows, and shuffled chunks.

    ``run_tag`` suffixes cycle ids and upload keys so repeated runs against the
    same SQLite file stay independent (the restart/idempotency narrative still
    happens inside one run via two service instances).
    """
    tag = run_tag or f"{seed}-{uuid.uuid4().hex[:10]}"
    rng = random.Random(seed)
    specs = _cell_specs()

    prev_spec = CycleSpec(
        cycle_id=f"TC-20261210-DAY-{tag}",
        window_start_ts=DAY_START,
        window_end_ts=DAY_START + WINDOW_SECONDS,
        cells=specs,
        dosing_version="dose-v1.0",
        note="day shift settled cycle",
    )
    cur_spec = CycleSpec(
        cycle_id=f"TC-20261211-NIGHT-{tag}",
        window_start_ts=NIGHT_START,
        window_end_ts=NIGHT_START + WINDOW_SECONDS,
        cells=specs,
        dosing_version="dose-v1.0",
        note="night shift restart-resume incident cycle",
    )
    conc_spec = CycleSpec(
        cycle_id=f"TC-20261211-CONC-{tag}",
        window_start_ts=NIGHT_START,
        window_end_ts=NIGHT_START + WINDOW_SECONDS,
        cells=specs,
        dosing_version="dose-v1.0",
        note="concurrent posting parity cycle",
    )
    gate_spec = CycleSpec(
        cycle_id=f"TC-20261211-GATE-{tag}",
        window_start_ts=NIGHT_START,
        window_end_ts=NIGHT_START + WINDOW_SECONDS,
        cells=(
            CellCycleSpec(
                cell_id="TANK-N01",
                cell_class=CELL_CLASS_NEW,
                expected_slots=EXPECTED_SLOTS,
                empty_slots=EMPTY_SLOTS["TANK-N01"],
                dosing_version="dose-v1.0",
            ),
        ),
        dosing_version="dose-v1.0",
    )

    prev_rows: list[dict[str, Any]] = []
    cur_rows: list[dict[str, Any]] = []
    for idx, (cell_id, klass, target_cd, _base, _slope) in enumerate(CELL_PROFILES):
        for slot in EXPECTED_SLOTS:
            cd_prev = target_cd + rng.uniform(-2.5, 2.5)
            peel_prev = _peel_for(klass, cd_prev, random.Random(seed + 1000 + idx * 10 + slot), shift=-0.015)
            prev_rows.append(
                _make_row(
                    cycle_tag="PREV", cell_id=cell_id, klass=klass, slot=slot,
                    ts=DAY_START + 900.0 + slot * 600.0, cd=cd_prev, peel=peel_prev,
                    seed=seed + 100, reading_id=f"PREV-{cell_id}-S{slot}",
                )
            )
            cd_cur = target_cd + rng.uniform(-2.5, 2.5)
            peel_cur = _peel_for(klass, cd_cur, random.Random(seed + 2000 + idx * 10 + slot))
            cur_rows.append(
                _make_row(
                    cycle_tag="CUR", cell_id=cell_id, klass=klass, slot=slot,
                    ts=NIGHT_START + 900.0 + slot * 600.0 + rng.uniform(-30, 30),
                    cd=cd_cur, peel=peel_cur, seed=seed + 200,
                    reading_id=f"CUR-{cell_id}-S{slot}",
                )
            )

    # Empty-slot frames (空位): padding / offline PLC rows.
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-N01", klass=CELL_CLASS_NEW, slot=9,
            ts=NIGHT_START + 1200.0, cd=266.0, peel=0.0, seed=seed + 301,
            is_padding=True, reading_id="CUR-TANK-N01-EMPTY9",
        )
    )
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-O01", klass=CELL_CLASS_LEGACY, slot=7,
            ts=NIGHT_START + 1200.0, cd=348.0, peel=0.0, seed=seed + 302,
            cell_online=False, reading_id="CUR-TANK-O01-OFF7",
        )
    )
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-O03", klass=CELL_CLASS_LEGACY, slot=8,
            ts=NIGHT_START + 1200.0, cd=372.0, peel=0.0, seed=seed + 303,
            is_padding=True, reading_id="CUR-TANK-O03-EMPTY8",
        )
    )

    # Overdue samples (超期采样) from the previous window with extreme peel.
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-O01", klass=CELL_CLASS_LEGACY, slot=12,
            ts=NIGHT_START - 7200.0, cd=402.0, peel=0.92, seed=seed + 401,
            reading_id="CUR-TANK-O01-OVERDUE12", voltage=398.0,
        )
    )
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-O02", klass=CELL_CLASS_LEGACY, slot=13,
            ts=NIGHT_START - 10800.0, cd=410.0, peel=0.88, seed=seed + 402,
            reading_id="CUR-TANK-O02-OVERDUE13", voltage=402.0,
        )
    )

    # Corrupted / causally-future rows.
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-S01", klass=CELL_CLASS_STANDARD, slot=20,
            ts=NIGHT_START + 1500.0, cd=float("nan"), peel=0.2, seed=seed + 501,
            reading_id="CUR-TANK-S01-NAN",
        )
    )
    sentinel = _make_row(
        cycle_tag="CUR", cell_id="TANK-N02", klass=CELL_CLASS_NEW, slot=20,
        ts=NIGHT_START + 1500.0, cd=274.0, peel=-9999.0, seed=seed + 502,
        reading_id="CUR-TANK-N02-SENTINEL",
    )
    cur_rows.append(sentinel)
    cur_rows.append(
        _make_row(
            cycle_tag="CUR", cell_id="TANK-N01", klass=CELL_CLASS_NEW, slot=20,
            ts=NIGHT_START + WINDOW_SECONDS + 3600.0, cd=268.0, peel=0.1, seed=seed + 503,
            reading_id="CUR-TANK-N01-FUTURE",
        )
    )

    # Shuffled round-robin chunks (each chunk mixes cells and junk).
    shuffle_rng = random.Random(seed + 77)
    shuffled = list(cur_rows)
    shuffle_rng.shuffle(shuffled)
    chunks: list[list[dict[str, Any]]] = [shuffled[i::5] for i in range(5)]
    # A re-delivered VALID row under a NEW upload key after restart: its original
    # lives in chunk 0 (uploaded before the restart); the copy rides chunk 3.
    valid_chunk0 = next(row for row in chunks[0] if _is_clean_active_row(row))
    chunks[3].append(dict(valid_chunk0))

    conc_shuffled = list(cur_rows)
    random.Random(seed + 88).shuffle(conc_shuffled)
    conc_shards = [conc_shuffled[i::8] for i in range(8)]

    new_only_rows = [row for row in cur_rows if row.get("cell_class") == CELL_CLASS_NEW]
    new_spec = CycleSpec(
        cycle_id=f"TC-20261211-NEWONLY-{tag}",
        window_start_ts=NIGHT_START,
        window_end_ts=NIGHT_START + WINDOW_SECONDS,
        cells=tuple(c for c in specs if c.cell_class == CELL_CLASS_NEW),
        dosing_version="dose-v1.0",
    )

    one_slot_row = next(
        row for row in cur_rows
        if row["cell_id"] == "TANK-N01" and row["reading_id"] == "CUR-TANK-N01-S1"
    )
    gate_rows = [dict(one_slot_row)]

    return {
        "prev_spec": prev_spec,
        "cur_spec": cur_spec,
        "conc_spec": conc_spec,
        "gate_spec": gate_spec,
        "prev_rows": prev_rows,
        "cur_rows": cur_rows,
        "chunks": chunks,
        "conc_shards": conc_shards,
        "new_spec": new_spec,
        "new_only_rows": new_only_rows,
        "gate_rows": gate_rows,
    }


def _add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def run_narrative_scenario(
    db_path: str | Path | None = None,
    seed: int = TASK_SEED,
    *,
    cleanup: bool = True,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Run the full incident narrative and return the check report."""
    tag = run_tag or f"{seed}-{uuid.uuid4().hex[:10]}"
    fixture = build_narrative_fixture(seed, run_tag=tag)
    key_prefix = f"{tag}/"
    checks: list[dict[str, Any]] = []
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="tank-cycle-")
        db_path = Path(temp_dir.name) / "tank_cycle_narrative.sqlite3"
    db_path = str(db_path)

    svc_a: TankCycleReconcileService | None = None
    svc_b: TankCycleReconcileService | None = None
    svc_c: TankCycleReconcileService | None = None
    conc_svc: TankCycleReconcileService | None = None
    ref_svc = TankCycleReconcileService(":memory:")
    try:
        svc_a = TankCycleReconcileService(db_path)
        svc_b = None
        svc_c = None

        # ---- Previous day cycle: establish the last book values ----------
        svc_a.register_cycle(fixture["prev_spec"])
        prev_receipt = svc_a.upload(
            fixture["prev_spec"].cycle_id, fixture["prev_rows"],
            upload_key=key_prefix + "day-full-upload", batch_key=key_prefix + "day-batch", chunk_seq=0,
        )
        prev_settlement = svc_a.finalize(
            fixture["prev_spec"].cycle_id, load_factor=0.2, now=FIXED_NOW - 86400,
        )
        assert prev_settlement.report is not None
        prev_peel = prev_settlement.report.peel_map()
        _add_check(
            checks, "previous_cycle_settled",
            prev_settlement.settled and prev_receipt.applied_count == len(fixture["prev_rows"]),
            {"peel": prev_peel, "applied": prev_receipt.applied_count},
        )

        # ---- Concurrent posting leg (8 threads, mixed junk) --------------
        # Runs against a dedicated in-memory store so the file-backed night
        # cycle's "previous book value" remains unambiguously the day cycle.
        conc_svc = TankCycleReconcileService(":memory:")
        conc_svc.register_cycle(fixture["conc_spec"])
        conc_receipts: list[dict[str, Any]] = []
        conc_errors: list[str] = []

        def _post_shard(idx: int, shard: list[dict[str, Any]]) -> dict[str, Any]:
            try:
                receipt = conc_svc.upload(
                    fixture["conc_spec"].cycle_id, shard,
                    upload_key=f"conc-shard-{idx}", batch_key=f"conc-batch-{idx}", chunk_seq=idx,
                )
                return receipt.to_dict()
            except Exception as exc:  # pragma: no cover - recorded as failure
                conc_errors.append(repr(exc))
                raise

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(_post_shard, idx, shard)
                for idx, shard in enumerate(fixture["conc_shards"])
            ]
            conc_receipts = [future.result() for future in futures]

        conc_settlement = conc_svc.finalize(
            fixture["conc_spec"].cycle_id, load_factor=0.92, now=FIXED_NOW,
        )
        conc_reference = ref_svc.compute_whole_report(
            fixture["conc_spec"], fixture["cur_rows"], load_factor=0.92, now=FIXED_NOW,
        )
        conc_svc.close()
        conc_svc = None
        assert conc_settlement.report is not None and conc_reference.report is not None
        conc_digest_match = (
            conc_settlement.report.report_digest == conc_reference.report.report_digest
            and conc_settlement.report.peel_map() == conc_reference.report.peel_map()
        )
        _add_check(
            checks, "concurrent_posting_parity",
            conc_digest_match and not conc_errors and len(conc_receipts) == 8,
            {
                "digest_match": conc_digest_match,
                "conc_digest": conc_settlement.report.report_digest,
                "reference_digest": conc_reference.report.report_digest,
                "shard_applied": [r["applied_count"] for r in conc_receipts],
                "errors": conc_errors,
            },
        )

        # ---- Night cycle: upload chunks 0-1, then "restart" -------------
        cur_id = fixture["cur_spec"].cycle_id
        svc_a.register_cycle(fixture["cur_spec"])
        r0 = svc_a.upload(cur_id, fixture["chunks"][0], upload_key=key_prefix + "night-chunk-0", chunk_seq=0)
        r1 = svc_a.upload(cur_id, fixture["chunks"][1], upload_key=key_prefix + "night-chunk-1", chunk_seq=1)
        gate_partial_a = svc_a.status(cur_id)
        gate_hold_a = all(
            gate_partial_a.ledger_peel.get(cid, {}).get("source") == "previous_cycle"
            and gate_partial_a.ledger_peel.get(cid, {}).get("peel_rate") == prev_peel.get(cid)
            for cid in ("TANK-N01", "TANK-N02")
        )
        _add_check(
            checks, "ledger_keeps_previous_result_while_collecting",
            (not gate_partial_a.complete) and gate_hold_a,
            {
                "complete": gate_partial_a.complete,
                "n01_ledger": gate_partial_a.ledger_peel.get("TANK-N01"),
                "n02_ledger": gate_partial_a.ledger_peel.get("TANK-N02"),
                "previous_n01": prev_peel.get("TANK-N01"),
            },
        )
        svc_a.close()
        svc_a = None

        # ---- Restart: new service over the same WAL file ------------------
        svc_b = TankCycleReconcileService(db_path)
        resumed_status = svc_b.resume(cur_id)
        replay = svc_b.upload(
            cur_id, fixture["chunks"][0], upload_key=key_prefix + "night-chunk-0", chunk_seq=0
        )
        # Remaining chunks arrive OUT OF ORDER: 4, then 2, then 3.
        r4 = svc_b.upload(cur_id, fixture["chunks"][4], upload_key=key_prefix + "night-chunk-4", chunk_seq=4)
        r2 = svc_b.upload(cur_id, fixture["chunks"][2], upload_key=key_prefix + "night-chunk-2", chunk_seq=2)
        r3 = svc_b.upload(cur_id, fixture["chunks"][3], upload_key=key_prefix + "night-chunk-3", chunk_seq=3)

        gate_partial_b = svc_b.status(cur_id)
        gate_hold_b = all(
            gate_partial_b.ledger_peel.get(cid, {}).get("source") == "previous_cycle"
            and gate_partial_b.ledger_peel.get(cid, {}).get("peel_rate") == prev_peel.get(cid)
            for cid in ("TANK-N01", "TANK-N02")
        )
        _add_check(
            checks, "restart_resume_replays_idempotent_key",
            replay.replayed and replay.applied_count == 0
            and not r0.replayed and r0.applied_count > 0 and gate_hold_b,
            {
                "replay_replayed": replay.replayed,
                "replay_applied": replay.applied_count,
                "chunk0_applied": r0.applied_count,
                "chunk_duplicate_cycle": r3.duplicate_cycle_count,
                "status_revision": resumed_status.revision,
                "n01_ledger_after_restart": gate_partial_b.ledger_peel.get("TANK-N01"),
            },
        )

        settlement = svc_b.finalize(cur_id, load_factor=0.92, now=FIXED_NOW)
        assert settlement.report is not None and settlement.decision is not None

        # ---- One-shot whole-tank report reference -------------------------
        reference = ref_svc.compute_whole_report(
            fixture["cur_spec"], fixture["cur_rows"], load_factor=0.92, now=FIXED_NOW,
        )
        assert reference.report is not None
        report_match = (
            settlement.report.report_digest == reference.report.report_digest
            and settlement.report.peel_map() == reference.report.peel_map()
        )
        canonical_counts_match = all(
            (
                settlement.report.cell(cid).slot_count
                == reference.report.cell(cid).slot_count
                and settlement.report.cell(cid).observation_count
                == reference.report.cell(cid).observation_count
            )
            for cid in settlement.report.peel_map()
        )
        _add_check(
            checks, "resumed_out_of_order_equals_whole_tank_report",
            report_match and canonical_counts_match,
            {
                "digest_match": report_match,
                "resumed_digest": settlement.report.report_digest,
                "whole_digest": reference.report.report_digest,
                "resumed_peel": settlement.report.peel_map(),
                "whole_peel": reference.report.peel_map(),
            },
        )

        # ---- New-cell isolation vs new-only isolated computation ----------
        new_only = ref_svc.compute_whole_report(
            fixture["new_spec"], fixture["new_only_rows"], load_factor=0.92, now=FIXED_NOW,
        )
        assert new_only.report is not None
        n01 = settlement.report.cell("TANK-N01")
        n02 = settlement.report.cell("TANK-N02")
        n01_iso = new_only.report.cell("TANK-N01")
        n02_iso = new_only.report.cell("TANK-N02")
        isolated_match = (
            n01 is not None and n02 is not None
            and n01.peel_rate == n01_iso.peel_rate
            and n02.peel_rate == n02_iso.peel_rate
        )
        decision = settlement.decision
        n_group = decision.cohort_of("TANK-N01")
        o_group = decision.cohort_of("TANK-O01")
        separation_new_legacy = any(
            {s["cell_a"], s["cell_b"]} == {"TANK-N01", "TANK-O01"}
            and s["reason_code"] == "cell_class_mismatch"
            for s in decision.separations
        )
        no_mixed_group = all(
            len({settlement.report.cell(c).cell_class for c in g.cell_ids}) == 1
            for g in decision.groups
        )
        _add_check(
            checks, "new_cells_not_biased_by_old_high_current_tanks",
            isolated_match and no_mixed_group and separation_new_legacy
            and n_group is not None and set(n_group.cell_ids) == {"TANK-N01", "TANK-N02"}
            and o_group is not None and "TANK-N01" not in o_group.cell_ids,
            {
                "n01_settled": n01.peel_rate if n01 else None,
                "n01_isolated_new_only": n01_iso.peel_rate,
                "n02_settled": n02.peel_rate if n02 else None,
                "n02_isolated_new_only": n02_iso.peel_rate,
                "new_cohort": None if n_group is None else n_group.to_dict(),
                "separation_pairs": [
                    s for s in decision.separations
                    if {s["cell_a"], s["cell_b"]} & {"TANK-N01", "TANK-N02"}
                ],
            },
        )

        # ---- Counterfactual contamination evidence ------------------------
        cont = {item.cell_id: item for item in settlement.report.contamination}
        cont_ok = all(
            Decimal(cont[cid].isolated_peel_rate) != Decimal(cont[cid].naive_mixed_peel_rate)
            and cont[cid].drift_delta not in ("0.000000", "0")
            for cid in ("TANK-N01", "TANK-N02")
        )
        _add_check(
            checks, "naive_pooling_bias_quantified_as_basis",
            cont_ok,
            {cid: cont[cid].to_dict() for cid in ("TANK-N01", "TANK-N02", "TANK-O01")},
        )

        # ---- Empty slots / overdue / junk accounting ---------------------
        audit = settlement.report.audit_counts
        empty_ok = (
            n01.slot_count == SLOT_COUNT and n01.empty_slot_count >= 1
            and settlement.report.cell("TANK-O01").slot_count == SLOT_COUNT
            and settlement.report.cell("TANK-O01").empty_slot_count >= 1
        )
        junk_ok = all(
            audit.get(code, 0) >= expected
            for code, expected in (
                ("overdue_sample", 2),
                ("non_finite_metric", 1),
                ("sentinel_metric", 1),
                ("future_harvest_cutoff", 1),
                ("padding_mask", 2),
                ("cell_offline", 1),
            )
        )
        dup_ok = r3.duplicate_cycle_count == 1
        _add_check(
            checks, "empty_slots_overdue_and_corrupt_samples_isolated",
            empty_ok and junk_ok and dup_ok,
            {"audit_counts": audit, "r3_duplicate_cycle": r3.duplicate_cycle_count,
             "n01": n01.to_dict() if n01 else None,
             "o01": settlement.report.cell("TANK-O01").to_dict()},
        )

        # ---- Publish gate on a later incomplete cycle ---------------------
        svc_b.register_cycle(fixture["gate_spec"])
        gate_up = svc_b.upload(
            fixture["gate_spec"].cycle_id, fixture["gate_rows"],
            upload_key=key_prefix + "gate-chunk-0", chunk_seq=0,
        )
        gate_settlement = svc_b.finalize(fixture["gate_spec"].cycle_id)
        gate_ledger_n01 = gate_settlement.ledger_peel.get("TANK-N01", {})
        gate_ok = (
            not gate_settlement.settled
            and set(gate_settlement.missing.get("TANK-N01", [])) == {2, 3, 4, 5, 6}
            and gate_ledger_n01.get("source") == "previous_cycle"
            and gate_ledger_n01.get("peel_rate") == settlement.ledger_peel["TANK-N01"]["peel_rate"]
            and gate_up.applied_count == 1
        )
        strict_raised = False
        try:
            svc_b.finalize(fixture["gate_spec"].cycle_id, strict=True)
        except Exception:
            strict_raised = True
        _add_check(
            checks, "incomplete_cycle_keeps_last_settled_result",
            gate_ok and strict_raised,
            {"settled": gate_settlement.settled, "missing": gate_settlement.missing,
             "ledger_n01": gate_ledger_n01, "strict_raised": strict_raised},
        )
        svc_b.close()
        svc_b = None

        # ---- Persisted basis readable from a fresh process/service ---------
        svc_c = TankCycleReconcileService(db_path)
        row = svc_c.store.get_spec_row(cur_id)
        persisted_decision = json.loads(row["decision_json"]) if row and row.get("decision_json") else None
        last_n01 = svc_c.store.latest_cell_result("TANK-N01")
        basis_ok = bool(
            row and row["status"] == "settled" and row.get("report_digest") == settlement.report.report_digest
            and persisted_decision and persisted_decision.get("rationale")
            and any(g.get("basis") for g in persisted_decision["groups"])
            and last_n01 and last_n01["cycle_id"] == cur_id
        )
        fresh_status = svc_c.status(cur_id)
        fresh_ok = fresh_status.status == "settled" and fresh_status.published_report is not None
        _add_check(
            checks, "grouping_basis_persisted_with_ledger_entry",
            basis_ok and fresh_ok,
            {"db_row_status": None if row is None else row["status"],
             "decision_rationale": None if persisted_decision is None else persisted_decision["rationale"],
             "group_count": None if persisted_decision is None else len(persisted_decision["groups"]),
             "last_n01_cycle": None if last_n01 is None else last_n01["cycle_id"]},
        )
        svc_c.close()
        svc_c = None
        ref_svc.close()

        all_ok = all(check["passed"] for check in checks)
        return {
            "all_invariants_ok": all_ok,
            "seed": seed,
            "run_tag": tag,
            "db_path": db_path,
            "checks": checks,
            "fixture_summary": {
                "current_rows": len(fixture["cur_rows"]),
                "chunk_sizes": [len(chunk) for chunk in fixture["chunks"]],
                "conc_shard_sizes": [len(shard) for shard in fixture["conc_shards"]],
                "cells": [c.cell_id for c in fixture["cur_spec"].cells],
            },
            "previous_cycle_peel": prev_peel,
            "whole_report": reference.to_dict(),
            "resumed_settlement": settlement.to_dict(),
            "concurrency": {
                "digest_match": conc_digest_match,
                "conc_digest": conc_settlement.report.report_digest,
                "reference_digest": conc_reference.report.report_digest,
                "receipts": conc_receipts,
            },
            "incomplete_gate": gate_settlement.to_dict(),
        }
    finally:
        if svc_a is not None:
            svc_a.close()
        if svc_b is not None:
            svc_b.close()
        if svc_c is not None:
            svc_c.close()
        if conc_svc is not None:
            conc_svc.close()
        ref_svc.close()
        if temp_dir is not None and cleanup:
            temp_dir.cleanup()
