"""Flat compatibility re-export for the tank-cycle reconciliation package.

The canonical implementation lives in
:mod:`cathode_copper_accum.tank_cycle_reconcile`; this module exists so
callers using the shorter ``cycle_reconcile`` import path get the same API.
"""

from .tank_cycle_reconcile import *  # noqa: F401,F403
from .tank_cycle_reconcile import (  # noqa: F401
    BasisFactor,
    CellCycleSpec,
    CellPeelResult,
    CohortContamination,
    CohortGroup,
    CohortPolicy,
    CycleConflictError,
    CycleIncompleteError,
    CycleNotFoundError,
    CyclePeelReport,
    CycleSettlement,
    CycleSpec,
    CycleStatus,
    CycleUploadReceipt,
    GroupingDecision,
    TankCycleReconcileService,
    TankCycleService,
    build_narrative_fixture,
    plan_grouping,
    run_narrative_scenario,
)

TankCycleReconciler = TankCycleReconcileService
PeelRateReconciler = TankCycleReconcileService

__all__ = [
    "TankCycleReconcileService",
    "TankCycleService",
    "TankCycleReconciler",
    "PeelRateReconciler",
    "CycleSpec",
    "CellCycleSpec",
    "CohortPolicy",
    "CycleStatus",
    "CycleUploadReceipt",
    "CycleSettlement",
    "CyclePeelReport",
    "CellPeelResult",
    "CohortContamination",
    "GroupingDecision",
    "CohortGroup",
    "BasisFactor",
    "plan_grouping",
    "run_narrative_scenario",
    "build_narrative_fixture",
    "CycleNotFoundError",
    "CycleConflictError",
    "CycleIncompleteError",
]
