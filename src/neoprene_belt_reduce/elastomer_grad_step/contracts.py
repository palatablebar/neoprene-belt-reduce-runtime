"""Contracts for micro-batch gradient accumulation and epoch-fenced regression steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class EpochFenceError(ValueError):
    """Raised when a digest from a stale or future recipe epoch reaches the optimizer."""


@dataclass(frozen=True)
class GradStepConfig:
    """Hyperparameters for clamped diagonal-preconditioned regression updates."""

    learning_rate: float = 0.05
    l2_penalty: float = 0.001
    diag_beta: float = 0.9
    diag_eps: float = 1e-8
    grad_clip_abs: float = 2.5

    def to_dict(self) -> dict[str, float]:
        return {
            "learning_rate": self.learning_rate,
            "l2_penalty": self.l2_penalty,
            "diag_beta": self.diag_beta,
            "diag_eps": self.diag_eps,
            "grad_clip_abs": self.grad_clip_abs,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> GradStepConfig:
        return cls(
            learning_rate=float(data["learning_rate"]),
            l2_penalty=float(data["l2_penalty"]),
            diag_beta=float(data["diag_beta"]),
            diag_eps=float(data["diag_eps"]),
            grad_clip_abs=float(data["grad_clip_abs"]),
        )


@dataclass(frozen=True)
class OptimizerSnapshot:
    """Committed regression weights and diagonal preconditioner state."""

    recipe_version: int
    step_count: int
    weights: tuple[float, float, float, float]
    bias: float
    diag_second_moment: tuple[float, float, float, float]
    bias_second_moment: float

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_version": self.recipe_version,
            "step_count": self.step_count,
            "weights": list(self.weights),
            "bias": self.bias,
            "diag_second_moment": list(self.diag_second_moment),
            "bias_second_moment": self.bias_second_moment,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> OptimizerSnapshot:
        raw_w = [float(v) for v in data["weights"]]  # type: ignore[union-attr]
        raw_v = [float(v) for v in data["diag_second_moment"]]  # type: ignore[union-attr]
        return cls(
            recipe_version=int(data["recipe_version"]),
            step_count=int(data["step_count"]),
            weights=(raw_w[0], raw_w[1], raw_w[2], raw_w[3]),
            bias=float(data["bias"]),
            diag_second_moment=(raw_v[0], raw_v[1], raw_v[2], raw_v[3]),
            bias_second_moment=float(data["bias_second_moment"]),
        )


@dataclass(frozen=True)
class GradCommitResult:
    """Audit output of a single committed micro-batch gradient step."""

    recipe_version: int
    step_count: int
    consumed_samples: int
    consumed_weight: float
    clamped_grads: tuple[float, float, float, float]
    clamped_bias_grad: float
    weights: tuple[float, float, float, float]
    bias: float
    clipped_flags: tuple[bool, bool, bool, bool, bool]
