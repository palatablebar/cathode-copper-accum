"""Unit tests for cellhouse_slice telemetry intake, filtering, and sharding."""

from __future__ import annotations

import math
import unittest

from cathode_copper_accum.cellhouse_slice import (
    CellReading,
    CellhouseSliceService,
    SliceConfig,
    compute_batch_payload_hash,
    parse_cell_reading,
)


def _reading(
    rid: str,
    bank: str = "BANK-A",
    slot: int = 1,
    ts: float = 1000.0,
    density: float = 300.0,
    voltage: float = 285.0,
    peel: float = 0.15,
    is_padding: bool = False,
    cell_online: bool = True,
) -> CellReading:
    return CellReading(
        reading_id=rid,
        cell_bank=bank,
        cathode_slot=slot,
        harvest_ts=ts,
        current_density=density,
        cu_conc_gl=45.0,
        h2so4_conc_gl=175.0,
        additive_ratio=0.85,
        cell_voltage_mv=voltage,
        peel_rate=peel,
        is_padding=is_padding,
        cell_online=cell_online,
    )


class TestCellhouseSliceService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CellhouseSliceService(SliceConfig(shard_count=3))

    def test_causal_cutoff_rejects_future_harvest_rows(self) -> None:
        rows = [
            _reading("R1", ts=1000.0),
            _reading("R2", ts=1050.0),
            _reading("R3", ts=1051.0),
        ]
        sliced = self.svc.ingest_batch("b-causal", rows, cutoff_ts=1050.0)
        self.assertEqual(sliced.active_count, 2)
        self.assertEqual(sliced.rejected_count, 1)
        self.assertEqual(sliced.rejections[0].reason, "future_harvest_cutoff")

    def test_padding_offline_and_non_finite_sentinels_rejected(self) -> None:
        rows = [
            _reading("GOOD", slot=1),
            _reading("PAD", slot=2, is_padding=True),
            _reading("OFF", slot=3, cell_online=False),
            _reading("NAN", slot=4, density=math.nan),
            _reading("INF", slot=5, voltage=math.inf),
            _reading("SENT", slot=6, density=-9999.0),
        ]
        sliced = self.svc.ingest_batch("b-mask", rows)
        self.assertEqual([r.reading_id for r in sliced.active_readings], ["GOOD"])
        reasons = {rej.reading_id: rej.reason for rej in sliced.rejections}
        self.assertEqual(reasons["PAD"], "padding_mask")
        self.assertEqual(reasons["OFF"], "cell_offline")
        self.assertEqual(reasons["NAN"], "non_finite_metric")
        self.assertEqual(reasons["INF"], "non_finite_metric")
        self.assertEqual(reasons["SENT"], "sentinel_metric")

    def test_canonical_sorting_and_permutation_invariant_payload_hash(self) -> None:
        r1 = _reading("R2", bank="BANK-B", slot=2)
        r2 = _reading("R1", bank="BANK-A", slot=5)
        r3 = _reading("R0", bank="BANK-A", slot=1)
        s_a = self.svc.ingest_batch("b1", [r1, r2, r3])
        s_b = self.svc.ingest_batch("b1", [r3, r1, r2])
        self.assertEqual(s_a.payload_hash, s_b.payload_hash)
        self.assertEqual([r.reading_id for r in s_a.active_readings], ["R0", "R1", "R2"])
        self.assertEqual(
            compute_batch_payload_hash([r1, r2, r3]),
            compute_batch_payload_hash([r2, r3, r1]),
        )

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        rows = [_reading("DUP", bank="BANK-A", slot=3), _reading("DUP", bank="BANK-A", slot=3)]
        sliced = self.svc.ingest_batch("b-dup", rows)
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.rejections[0].reason, "duplicate_reading_key")

    def test_deterministic_sharding_preserves_all_readings_regardless_of_order(self) -> None:
        rows = [_reading(f"R{i}", bank=f"BANK-{i % 2}", slot=i) for i in range(15)]
        shards_a = self.svc.shard_by_canonical_key(rows, shard_count=3)
        shards_b = self.svc.shard_by_canonical_key(list(reversed(rows)), shard_count=3)
        self.assertEqual(sum(p.count for p in shards_a), 15)
        self.assertEqual(
            [p.readings for p in shards_a],
            [p.readings for p in shards_b],
        )

    def test_parse_dict_micro_batch_slicing_and_bank_grouping(self) -> None:
        raw = _reading("R-DICT", bank="BANK-Z", slot=7).to_dict()
        parsed = parse_cell_reading(raw)
        self.assertEqual(parsed.cell_bank, "BANK-Z")
        chunks = self.svc.slice_micro_batches([parsed, _reading("R2", bank="BANK-A")], batch_size=1)
        self.assertEqual(len(chunks), 2)
        grouped = self.svc.group_by_bank([parsed, _reading("R2", bank="BANK-A")])
        self.assertEqual(list(grouped.keys()), ["BANK-A", "BANK-Z"])
        with self.assertRaises(ValueError):
            self.svc.slice_micro_batches([parsed], batch_size=0)


if __name__ == "__main__":
    unittest.main()
