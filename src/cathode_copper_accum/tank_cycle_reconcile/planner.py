"""Load-aware cohort grouping: decide which tanks may be reduced together.

The planner is deliberately conservative about physical homogeneity:

* cells are compatible only when they share generation class (new / standard /
  legacy high-current), additive dosing version, and current-density band;
* at low load every cell is reduced independently (no batching risk);
* at full load (``load_factor >= merge_load_threshold``) compatible cells are
  packed into deterministic cohorts for joint tree reduction, while incompatible
  populations — the high-current old tanks vs the new tanks in the incident —
  are forced into separate cohorts;
* every group and every separation carries machine-readable ``BasisFactor``
  evidence and a Chinese rationale string that is persisted with the ledger
  settlement.

Grouping changes only execution scheduling: peel rates are always computed per
cell from its own canonical slot statistics, so a compatible joint cohort never
pools target values across cells.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Sequence

from .contracts import (
    BasisFactor,
    CellCycleSpec,
    CohortGroup,
    CohortPolicy,
    GroupingDecision,
    CycleObservation,
)
from .reducer import current_band_label, exact_decimal, infer_cell_class


@dataclass(frozen=True)
class CellGroupingProfile:
    """Grouping-relevant profile of one cell."""

    cell_id: str
    cell_class: str
    dosing_version: str
    current_band: str
    mean_current: Decimal
    registered: bool

    def compatibility_key(self, require_same_dosing: bool) -> tuple[str, str, str]:
        dosing = self.dosing_version if require_same_dosing else "*"
        return (self.cell_class, dosing, self.current_band)


def build_cell_profiles(
    spec: Any,
    observations_by_cell: Mapping[str, Sequence[CycleObservation]],
    policy: CohortPolicy,
) -> list[CellGroupingProfile]:
    """Derive deterministic grouping profiles from declared specs + observations."""
    spec_by_id: dict[str, CellCycleSpec] = {cell.cell_id: cell for cell in spec.cells}
    cell_ids = sorted(set(spec_by_id) | set(observations_by_cell))
    profiles: list[CellGroupingProfile] = []
    for cell_id in cell_ids:
        obs = list(observations_by_cell.get(cell_id, ()))
        currents = [exact_decimal(o.reading.current_density) for o in obs]
        if currents:
            mean_current = (sum(currents, Decimal("0")) / Decimal(len(currents))).quantize(
                Decimal("0.01")
            )
        else:
            mean_current = Decimal("0.00")
        spec_cell = spec_by_id.get(cell_id)
        explicit_class = spec_cell.normalized_class() if spec_cell is not None and spec_cell.cell_class else None
        cell_class = explicit_class or infer_cell_class(mean_current, policy)
        band = (
            spec_cell.current_band
            if spec_cell is not None and spec_cell.current_band
            else current_band_label(mean_current, policy.current_band_width)
        )
        dosing = (
            spec_cell.dosing_version
            if spec_cell is not None and spec_cell.dosing_version
            else spec.dosing_version
        )
        profiles.append(
            CellGroupingProfile(
                cell_id=cell_id,
                cell_class=cell_class,
                dosing_version=str(dosing),
                current_band=band,
                mean_current=mean_current,
                registered=spec_cell is not None,
            )
        )
    return profiles


def _load_from_inputs(
    load_factor: float | None,
    pending_count: int | None,
    compute_capacity: int | None,
) -> tuple[float, dict[str, Any]]:
    inputs: dict[str, Any] = {}
    if load_factor is not None:
        factor = float(load_factor)
        inputs["source"] = "explicit"
        inputs["requested_load_factor"] = factor
    elif pending_count is not None and compute_capacity:
        factor = max(0.0, min(1.0, int(pending_count) / max(1, int(compute_capacity))))
        inputs["source"] = "pending_vs_capacity"
        inputs["pending_count"] = int(pending_count)
        inputs["compute_capacity"] = int(compute_capacity)
    else:
        factor = 0.0
        inputs["source"] = "idle_default"
    factor = max(0.0, min(1.0, factor))
    inputs["load_factor"] = factor
    return factor, inputs


def _group_basis(
    profiles: Sequence[CellGroupingProfile],
    key: tuple[str, str, str],
    load_factor: float,
    policy: CohortPolicy,
    joint: bool,
) -> tuple[BasisFactor, ...]:
    classes = sorted({p.cell_class for p in profiles})
    dosings = sorted({p.dosing_version for p in profiles})
    bands = sorted({p.current_band for p in profiles})
    means = [p.mean_current for p in profiles]
    mean_range = f"{min(means):.2f}~{max(means):.2f}" if means else "n/a"
    return (
        BasisFactor(
            name="cell_class_affinity",
            expected="all cells share generation class",
            actual=",".join(classes),
            compatible=len(classes) == 1,
            detail="new 新槽 / standard 常规槽 / legacy 高电流老槽 不得跨级合算",
        ),
        BasisFactor(
            name="dosing_version_match",
            expected=policy and "same dosing recipe" if policy.require_same_dosing else "dosing check disabled",
            actual=",".join(dosings),
            compatible=len(dosings) == 1 or not policy.require_same_dosing,
            detail="添加剂/硫脲配方版本不同的槽不进入同一合批",
        ),
        BasisFactor(
            name="current_density_band",
            expected=f"same band width {policy.current_band_width} A/m2",
            actual=",".join(bands) + f" (mean {mean_range} A/m2)",
            compatible=len(bands) == 1,
            detail="电流区间接近才允许共享归一化与归约调度，避免高电流老槽带偏新槽",
        ),
        BasisFactor(
            name="load_pressure",
            expected=f"load_factor >= {policy.merge_load_threshold:.2f} 时才合批",
            actual=f"load_factor={load_factor:.2f}",
            compatible=(not joint) or load_factor + 1e-9 >= policy.merge_load_threshold,
            detail="低负载逐槽独立计算；满载且同质性满足时才合批省时间",
        ),
        BasisFactor(
            name="group_size_cap",
            expected=f"group_size <= {policy.max_group_size}",
            actual=f"group_size={len(profiles)}",
            compatible=len(profiles) <= policy.max_group_size,
            detail="超过上限按 cell_id 确定性拆分",
        ),
    )


def _separation_reason(a: CellGroupingProfile, b: CellGroupingProfile, policy: CohortPolicy) -> dict[str, Any]:
    if a.cell_class != b.cell_class:
        return {
            "cell_a": a.cell_id,
            "cell_b": b.cell_id,
            "reason_code": "cell_class_mismatch",
            "factor": "cell_class",
            "detail": f"{a.cell_id}={a.cell_class} 与 {b.cell_id}={b.cell_class} 槽龄/电流等级不同，强制分开计算",
        }
    if policy.require_same_dosing and a.dosing_version != b.dosing_version:
        return {
            "cell_a": a.cell_id,
            "cell_b": b.cell_id,
            "reason_code": "dosing_version_mismatch",
            "factor": "dosing_version",
            "detail": f"{a.cell_id}={a.dosing_version} 与 {b.cell_id}={b.dosing_version} 配方版本不同",
        }
    if a.current_band != b.current_band:
        return {
            "cell_a": a.cell_id,
            "cell_b": b.cell_id,
            "reason_code": "current_band_mismatch",
            "factor": "current_band",
            "detail": f"{a.cell_id}={a.current_band} 与 {b.cell_id}={b.current_band} 电流区间不兼容",
        }
    return {
        "cell_a": a.cell_id,
        "cell_b": b.cell_id,
        "reason_code": "split_by_size_cap",
        "factor": "group_size_cap",
        "detail": "同质性满足但超过合批上限，按确定性顺序拆分",
    }


def _digest_decision(cycle_id: str, load_factor: float, groups: Sequence[CohortGroup],
                     separations: Sequence[Mapping[str, Any]]) -> str:
    payload = {
        "cycle_id": cycle_id,
        "load_factor": load_factor,
        "groups": [
            {"cohort_id": g.cohort_id, "key": g.compatibility_key, "cells": list(g.cell_ids)}
            for g in groups
        ],
        "separations": [dict(s) for s in separations],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def plan_grouping(
    profiles: Sequence[CellGroupingProfile],
    load_factor: float | None = None,
    policy: CohortPolicy | None = None,
    *,
    cycle_id: str = "",
    pending_count: int | None = None,
    compute_capacity: int | None = None,
    now: float | None = None,
) -> GroupingDecision:
    """Return the deterministic grouping decision and its persisted basis."""
    policy = policy or CohortPolicy()
    factor, load_inputs = _load_from_inputs(load_factor, pending_count, compute_capacity)
    merge_enabled = factor + 1e-9 >= policy.merge_load_threshold
    now_ts = time.time() if now is None else float(now)

    ordered = sorted(profiles, key=lambda p: p.cell_id)
    groups: list[CohortGroup] = []
    separations: list[dict[str, Any]] = []

    if not merge_enabled:
        for idx, profile in enumerate(ordered):
            basis = _group_basis([profile], profile.compatibility_key(policy.require_same_dosing),
                                 factor, policy, joint=False)
            reason = "low_load_independent_compute"
            rationale = (
                f"负载 {factor:.2f} 低于合批阈值 {policy.merge_load_threshold:.2f}，"
                f"{profile.cell_id}（{profile.cell_class}/{profile.current_band}）逐槽独立计算，"
                "不承担合批串扰风险。"
            )
            groups.append(
                CohortGroup(
                    cohort_id=f"{cycle_id or 'cycle'}:G{idx + 1:02d}",
                    compatibility_key="single:" + ":".join(profile.compatibility_key(policy.require_same_dosing)),
                    cell_ids=(profile.cell_id,),
                    cell_class=profile.cell_class,
                    dosing_version=profile.dosing_version,
                    current_band=profile.current_band,
                    mean_current_density=str(profile.mean_current.quantize(Decimal("0.01"))),
                    joint_compute=False,
                    reason_code=reason,
                    rationale=rationale,
                    basis=basis,
                )
            )
    else:
        buckets: dict[tuple[str, str, str], list[CellGroupingProfile]] = {}
        for profile in ordered:
            buckets.setdefault(profile.compatibility_key(policy.require_same_dosing), []).append(profile)

        group_idx = 0
        bucket_keys = sorted(buckets)
        for key in bucket_keys:
            members = sorted(buckets[key], key=lambda p: p.cell_id)
            for start in range(0, len(members), policy.max_group_size):
                chunk = members[start : start + policy.max_group_size]
                group_idx += 1
                joint = len(chunk) > 1
                cohort_id = f"{cycle_id or 'cycle'}:G{group_idx:02d}"
                basis = _group_basis(chunk, key, factor, policy, joint)
                ids = tuple(p.cell_id for p in chunk)
                if joint:
                    reason = "full_load_homogeneous_joint_reduction"
                    rationale = (
                        f"满载（load={factor:.2f}≥{policy.merge_load_threshold:.2f}）："
                        f"{ '、'.join(ids) } 同为 {chunk[0].cell_class} 等级、"
                        f"{chunk[0].dosing_version} 配方、{chunk[0].current_band} 电流区间，"
                        f"允许并入同一计算队列做成对树归约以节省时间；各槽剥离率仍按自身槽位统计独立出账。"
                    )
                else:
                    reason = "full_load_singleton_cohort"
                    rationale = (
                        f"满载但 {chunk[0].cell_id} 为唯一兼容成员（{chunk[0].cell_class}/"
                        f"{chunk[0].current_band}），单独成组计算，不与异质槽合批。"
                    )
                groups.append(
                    CohortGroup(
                        cohort_id=cohort_id,
                        compatibility_key="|".join(key),
                        cell_ids=ids,
                        cell_class=chunk[0].cell_class,
                        dosing_version=chunk[0].dosing_version,
                        current_band=chunk[0].current_band,
                        mean_current_density=str(
                            (sum((p.mean_current for p in chunk), Decimal("0")) / Decimal(len(chunk))).quantize(
                                Decimal("0.01")
                            )
                        ),
                        joint_compute=joint,
                        reason_code=reason,
                        rationale=rationale,
                        basis=basis,
                    )
                )

        # Every cross-cohort pair is an explicit, evidence-backed separation.
        by_cell = {p.cell_id: p for p in ordered}
        group_of_cell: dict[str, CohortGroup] = {}
        for group in groups:
            for cid in group.cell_ids:
                group_of_cell[cid] = group
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                ga, gb = group_of_cell[a.cell_id], group_of_cell[b.cell_id]
                if ga is not gb:
                    separations.append(_separation_reason(a, b, policy))

    rationale_parts = [
        f"槽次 {cycle_id or '-'} 合批决策：load_factor={factor:.2f}，"
        f"{'启用同质性合批' if merge_enabled else '低负载逐槽独立'}，共 {len(groups)} 个计算组。"
    ]
    joint_groups = [g for g in groups if g.joint_compute]
    if joint_groups:
        rationale_parts.append(
            "合批组：" + "；".join(f"{g.cohort_id}[{ '、'.join(g.cell_ids) }]" for g in joint_groups)
        )
    if separations:
        reason_counts: dict[str, int] = {}
        for sep in separations:
            reason_counts[str(sep["reason_code"])] = reason_counts.get(str(sep["reason_code"]), 0) + 1
        rationale_parts.append(
            "强制分开 "
            + "、".join(f"{code}×{count}" for code, count in sorted(reason_counts.items()))
            + "；高电流老槽与新槽永不共组，新槽结果不被带偏。"
        )
    else:
        rationale_parts.append("所有在册槽位同质性一致，无跨等级隔离对。")
    rationale = "".join(rationale_parts)

    digest = _digest_decision(cycle_id, factor, groups, separations)
    return GroupingDecision(
        cycle_id=cycle_id,
        load_factor=factor,
        load_inputs=load_inputs,
        merge_enabled=merge_enabled,
        policy=policy.to_dict(),
        groups=tuple(groups),
        separations=tuple(separations),
        rationale=rationale,
        decision_digest=digest,
        created_at=now_ts,
    )


def assignment_map(decision: GroupingDecision) -> dict[str, CohortGroup]:
    """Map every cell id to its decided cohort group."""
    mapping: dict[str, CohortGroup] = {}
    for group in decision.groups:
        for cell_id in group.cell_ids:
            mapping[cell_id] = group
    return mapping
