"""Cathode copper starter-sheet nodule peel-rate micro-batch gradient accumulation."""

from .pipeline import PipelineConfig, TankhousePipeline, load_default_config

__version__ = "0.1.0"

__all__ = [
    "PipelineConfig",
    "TankhousePipeline",
    "load_default_config",
    "__version__",
]
