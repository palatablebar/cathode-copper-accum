"""Cross-batch dendrite short-circuit drift monitor and tank quarantine gate."""

from .contracts import (
    BankDriftRecord,
    DosingFenceError,
    DriftGateConfig,
    DriftGateVerdict,
    DriftSnapshot,
)
from .service import (
    DendriteDriftGateService,
    compute_shifted_bank_weights,
)

__all__ = [
    "BankDriftRecord",
    "DosingFenceError",
    "DriftGateConfig",
    "DriftGateVerdict",
    "DriftSnapshot",
    "DendriteDriftGateService",
    "compute_shifted_bank_weights",
]
