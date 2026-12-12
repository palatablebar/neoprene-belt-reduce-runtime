"""Micro-batch gradient accumulator with per-feature clamping and rollback purge."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from neoprene_belt_reduce.tooth_shard_reduce.contracts import (
    NUM_FEATURES,
    REDUCE_SCALE,
    ToothShardDigest,
)

from .contracts import (
    EpochFenceError,
    GradCommitResult,
    GradStepConfig,
    OptimizerSnapshot,
)

_SCALE_DEC = Decimal(REDUCE_SCALE)
_QUANT_DEC = Decimal("0.000000000001")


def _quant(val: Decimal) -> float:
    return float(val.quantize(_QUANT_DEC, rounding=ROUND_HALF_EVEN))


def _clamp_decimal(val: Decimal, limit: Decimal) -> tuple[Decimal, bool]:
    if val > limit:
        return (limit, True)
    if val < -limit:
        return (-limit, True)
    return (val, False)


class ElastomerGradStepService:
    """Accumulates fixed-point shard digests and applies clamped preconditioned steps."""

    def __init__(
        self,
        config: GradStepConfig | None = None,
        recipe_version: int = 1,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float = 0.0,
    ) -> None:
        cfg = config or GradStepConfig()
        if cfg.learning_rate <= 0.0 or cfg.grad_clip_abs <= 0.0 or cfg.diag_eps <= 0.0:
            raise ValueError("learning_rate, grad_clip_abs, and diag_eps must be > 0")
        if not (0.0 <= cfg.diag_beta < 1.0):
            raise ValueError("diag_beta must lie in [0.0, 1.0)")
        self._config = cfg
        self._recipe_version = recipe_version
        self._step_count = 0
        if initial_weights is None:
            self._weights = [0.0, 0.0, 0.0, 0.0]
        else:
            if len(initial_weights) != NUM_FEATURES:
                raise ValueError(f"Expected {NUM_FEATURES} weights")
            self._weights = [float(v) for v in initial_weights]
        self._bias = float(initial_bias)
        self._diag_v = [0.0, 0.0, 0.0, 0.0]
        self._bias_v = 0.0
        self._pending_shards: list[str] = []
        self.purge_pending()

    @property
    def recipe_version(self) -> int:
        return self._recipe_version

    @property
    def pending_samples(self) -> int:
        return self._pending_samples

    @property
    def pending_shards(self) -> tuple[str, ...]:
        return tuple(self._pending_shards)

    def accumulate_digest(self, digest: ToothShardDigest) -> int:
        """Add an exact fixed-point shard digest to the uncommitted micro-batch buffer."""
        if digest.recipe_version != self._recipe_version:
            raise EpochFenceError(
                f"Digest epoch {digest.recipe_version} rejected by active epoch {self._recipe_version}"
            )
        if digest.active_count <= 0 or digest.weight_sum_fp <= 0:
            return self._pending_samples
        self._pending_samples += digest.active_count
        self._pending_weight_fp += digest.weight_sum_fp
        self._pending_target_fp += digest.target_sum_fp
        for j in range(NUM_FEATURES):
            self._pending_f_sums_fp[j] += digest.feature_sums_fp[j]
            self._pending_ft_sums_fp[j] += digest.feature_target_fp[j]
        for idx in range(NUM_FEATURES * NUM_FEATURES):
            self._pending_gram_fp[idx] += digest.gram_fp[idx]
        self._pending_shards.append(digest.shard_id)
        return self._pending_samples

    def purge_pending(self) -> None:
        """Drop all uncommitted micro-batch gradient buffers immediately."""
        self._pending_samples = 0
        self._pending_weight_fp = 0
        self._pending_f_sums_fp = [0, 0, 0, 0]
        self._pending_target_fp = 0
        self._pending_ft_sums_fp = [0, 0, 0, 0]
        self._pending_gram_fp = [0] * (NUM_FEATURES * NUM_FEATURES)
        self._pending_shards.clear()

    def commit_step(self) -> GradCommitResult:
        """Apply one clamped diagonal-preconditioned regression step from pending state."""
        if self._pending_samples <= 0 or self._pending_weight_fp <= 0:
            return GradCommitResult(
                self._recipe_version, self._step_count, 0, 0.0,
                (0.0, 0.0, 0.0, 0.0), 0.0,
                (self._weights[0], self._weights[1], self._weights[2], self._weights[3]),
                self._bias, (False, False, False, False, False),
            )

        w_decs = [Decimal(str(v)) for v in self._weights]
        b_dec, total_w = Decimal(str(self._bias)), Decimal(self._pending_weight_fp)
        l2_dec = Decimal(str(self._config.l2_penalty))
        clip_dec = Decimal(str(self._config.grad_clip_abs))
        beta_dec = Decimal(str(self._config.diag_beta))
        one_minus_beta = Decimal(1) - beta_dec
        lr_dec, eps_dec = Decimal(str(self._config.learning_rate)), Decimal(str(self._config.diag_eps))

        bias_num = b_dec * total_w - Decimal(self._pending_target_fp)
        for k in range(NUM_FEATURES):
            bias_num += w_decs[k] * Decimal(self._pending_f_sums_fp[k])
        clamped_bias_grad, bias_clipped = _clamp_decimal(bias_num / total_w, clip_dec)

        clamped_grads: list[Decimal] = []
        clipped_flags: list[bool] = []
        for j in range(NUM_FEATURES):
            grad_num = b_dec * Decimal(self._pending_f_sums_fp[j]) - Decimal(self._pending_ft_sums_fp[j])
            off = j * NUM_FEATURES
            for k in range(NUM_FEATURES):
                grad_num += w_decs[k] * Decimal(self._pending_gram_fp[off + k])
            c_grad, was_clipped = _clamp_decimal(grad_num / total_w + l2_dec * w_decs[j], clip_dec)
            clamped_grads.append(c_grad)
            clipped_flags.append(was_clipped)

        new_weights: list[float] = []
        new_diag_v: list[float] = []
        for j in range(NUM_FEATURES):
            next_v = beta_dec * Decimal(str(self._diag_v[j])) + one_minus_beta * clamped_grads[j] * clamped_grads[j]
            new_diag_v.append(_quant(next_v))
            new_weights.append(_quant(w_decs[j] - lr_dec * clamped_grads[j] / (next_v.sqrt() + eps_dec)))

        next_bv = beta_dec * Decimal(str(self._bias_v)) + one_minus_beta * clamped_bias_grad * clamped_bias_grad
        consumed_samples = self._pending_samples
        consumed_weight = _quant(total_w / _SCALE_DEC)
        self._weights, self._diag_v = new_weights, new_diag_v
        self._bias = _quant(b_dec - lr_dec * clamped_bias_grad / (next_bv.sqrt() + eps_dec))
        self._bias_v = _quant(next_bv)
        self._step_count += 1
        self.purge_pending()

        return GradCommitResult(
            self._recipe_version, self._step_count, consumed_samples, consumed_weight,
            (_quant(clamped_grads[0]), _quant(clamped_grads[1]), _quant(clamped_grads[2]), _quant(clamped_grads[3])),
            _quant(clamped_bias_grad),
            (self._weights[0], self._weights[1], self._weights[2], self._weights[3]),
            self._bias,
            (clipped_flags[0], clipped_flags[1], clipped_flags[2], clipped_flags[3], bias_clipped),
        )

    def predict_peel(self, features: Sequence[float]) -> float:
        if len(features) != NUM_FEATURES:
            raise ValueError(f"Expected {NUM_FEATURES} feature values")
        total = Decimal(str(self._bias))
        for j in range(NUM_FEATURES):
            val = float(features[j])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature at index {j}")
            total += Decimal(str(self._weights[j])) * Decimal(str(val))
        return _quant(total)

    def export_snapshot(self) -> OptimizerSnapshot:
        return OptimizerSnapshot(
            self._recipe_version,
            self._step_count,
            (self._weights[0], self._weights[1], self._weights[2], self._weights[3]),
            self._bias,
            (self._diag_v[0], self._diag_v[1], self._diag_v[2], self._diag_v[3]),
            self._bias_v,
        )

    def restore_snapshot(self, snapshot: OptimizerSnapshot) -> None:
        self._recipe_version = snapshot.recipe_version
        self._step_count = snapshot.step_count
        self._weights = list(snapshot.weights)
        self._bias = float(snapshot.bias)
        self._diag_v = list(snapshot.diag_second_moment)
        self._bias_v = float(snapshot.bias_second_moment)
        self.purge_pending()

    def reset_for_version(self, new_version: int) -> OptimizerSnapshot:
        self._recipe_version = new_version
        self._step_count = 0
        self._weights, self._diag_v = [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
        self._bias, self._bias_v = 0.0, 0.0
        self.purge_pending()
        return self.export_snapshot()
