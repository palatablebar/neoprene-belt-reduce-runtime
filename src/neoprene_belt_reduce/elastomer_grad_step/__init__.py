"""Clamped diagonal-preconditioned micro-batch gradient accumulation for peel regression."""

from .contracts import (
    EpochFenceError,
    GradCommitResult,
    GradStepConfig,
    OptimizerSnapshot,
)
from .service import ElastomerGradStepService

__all__ = [
    "EpochFenceError",
    "GradCommitResult",
    "GradStepConfig",
    "OptimizerSnapshot",
    "ElastomerGradStepService",
]
