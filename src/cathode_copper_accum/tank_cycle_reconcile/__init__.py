"""Tank-cycle (槽次) peel-rate reconciliation, resume parity, and cohort grouping.

Public entry points::

    from cathode_copper_accum.tank_cycle_reconcile import (
        TankCycleReconcileService, CycleSpec, CellCycleSpec, CohortPolicy,
        GroupingDecision, CycleSettlement, run_narrative_scenario,
    )

The service makes interrupted restart-resume and out-of-order batched uploads
produce exactly the same per-cell copper-nodule peel rate as a one-shot
whole-tank report, keeps the previous settled result on the ledger until a cycle
is complete, and only groups homogeneous tanks for joint computation with a
persisted, human-readable basis.
"""

from .contracts import (
    CYCLE_COLLECTING,
    CYCLE_SETTLED,
    CELL_CLASS_LEGACY,
    CELL_CLASS_NEW,
    CELL_CLASS_STANDARD,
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
    TankCycleError,
)
from .planner import CellGroupingProfile, assignment_map, build_cell_profiles, plan_grouping
from .scenario import TASK_SEED, build_narrative_fixture, run_narrative_scenario
from .service import TankCycleReconcileService, TankCycleService, TankCycleSettlementService
from .store import CycleSessionStore

__all__ = [
    # service / store
    "TankCycleReconcileService",
    "TankCycleService",
    "TankCycleSettlementService",
    "CycleSessionStore",
    # specs and reports
    "CycleSpec",
    "CellCycleSpec",
    "CohortPolicy",
    "CycleStatus",
    "CycleUploadReceipt",
    "CycleSettlement",
    "CyclePeelReport",
    "CellPeelResult",
    "CohortContamination",
    # grouping
    "GroupingDecision",
    "CohortGroup",
    "BasisFactor",
    "CellGroupingProfile",
    "plan_grouping",
    "build_cell_profiles",
    "assignment_map",
    # scenario probe
    "run_narrative_scenario",
    "build_narrative_fixture",
    "TASK_SEED",
    # constants / errors
    "CYCLE_COLLECTING",
    "CYCLE_SETTLED",
    "CELL_CLASS_NEW",
    "CELL_CLASS_STANDARD",
    "CELL_CLASS_LEGACY",
    "TankCycleError",
    "CycleNotFoundError",
    "CycleConflictError",
    "CycleIncompleteError",
]
