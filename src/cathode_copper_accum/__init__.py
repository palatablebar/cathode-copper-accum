"""Cathode copper starter-sheet nodule peel-rate micro-batch gradient accumulation."""

from .pipeline import PipelineConfig, TankhousePipeline, load_default_config
from .tank_cycle_reconcile import (
    CycleSpec,
    TankCycleReconcileService,
    TankCycleService,
    run_narrative_scenario,
)

__version__ = "0.1.0"

__all__ = [
    "PipelineConfig",
    "TankhousePipeline",
    "load_default_config",
    "TankCycleReconcileService",
    "TankCycleService",
    "CycleSpec",
    "run_narrative_scenario",
    "__version__",
]
