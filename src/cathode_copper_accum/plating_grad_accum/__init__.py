"""RMS-damped micro-batch gradient accumulator for cathode nodule peel-rate weights."""

from .contracts import (
    AccumConfig,
    EpochFenceError,
    GradCommitResult,
    GradSnapshot,
    PeelRateWeights,
)
from .service import PlatingGradAccumService

__all__ = [
    "AccumConfig",
    "EpochFenceError",
    "GradCommitResult",
    "GradSnapshot",
    "PeelRateWeights",
    "PlatingGradAccumService",
]
