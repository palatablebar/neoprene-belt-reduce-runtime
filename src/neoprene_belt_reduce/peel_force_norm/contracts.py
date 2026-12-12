"""Contracts for two-pass anchor-subtracted channel moment scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Mapping

FIXED_SCALE: int = 10**12
_PRECISION_CTX = getcontext()
if _PRECISION_CTX.prec < 50:
    _PRECISION_CTX.prec = 50


class NormVersionMismatchError(ValueError):
    """Raised when slice recipe version conflicts with active normalizer version."""


@dataclass(frozen=True)
class ChannelMomentState:
    """Exact anchor-shifted integer moments for a single sensor channel."""

    channel: str
    count: int
    anchor_fp: int
    sum_delta_fp: int
    sum_sq_delta_fp: int
    recipe_version: int = 1

    def mean_decimal(self) -> Decimal:
        if self.count <= 0:
            return Decimal(0)
        scale_dec = Decimal(FIXED_SCALE)
        return (Decimal(self.anchor_fp) + Decimal(self.sum_delta_fp) / Decimal(self.count)) / scale_dec

    def mean_value(self) -> float:
        return float(self.mean_decimal())

    def variance_decimal(self) -> Decimal:
        if self.count <= 0:
            return Decimal(0)
        numerator = self.count * self.sum_sq_delta_fp - self.sum_delta_fp * self.sum_delta_fp
        if numerator <= 0:
            return Decimal(0)
        denom = Decimal(self.count * self.count) * Decimal(FIXED_SCALE * FIXED_SCALE)
        return Decimal(numerator) / denom

    def std_decimal(self) -> Decimal:
        var = self.variance_decimal()
        if var <= 0:
            return Decimal(0)
        return var.sqrt()

    def std_value(self) -> float:
        return float(self.std_decimal())

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor_fp": str(self.anchor_fp),
            "sum_delta_fp": str(self.sum_delta_fp),
            "sum_sq_delta_fp": str(self.sum_sq_delta_fp),
            "recipe_version": self.recipe_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ChannelMomentState:
        return cls(
            channel=str(data["channel"]),
            count=int(data["count"]),
            anchor_fp=int(str(data["anchor_fp"])),
            sum_delta_fp=int(str(data["sum_delta_fp"])),
            sum_sq_delta_fp=int(str(data["sum_sq_delta_fp"])),
            recipe_version=int(data["recipe_version"]),
        )


@dataclass(frozen=True)
class NormSnapshot:
    """Serializable multi-channel normalization state bound to a recipe version."""

    recipe_version: int
    min_std: float
    channels: dict[str, ChannelMomentState]

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_version": self.recipe_version,
            "min_std": self.min_std,
            "channels": {
                name: state.to_dict() for name, state in sorted(self.channels.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> NormSnapshot:
        raw_channels = data["channels"]
        assert isinstance(raw_channels, Mapping)
        parsed = {
            str(name): ChannelMomentState.from_dict(state)
            for name, state in raw_channels.items()
        }
        return cls(
            recipe_version=int(data["recipe_version"]),
            min_std=float(data["min_std"]),
            channels=parsed,
        )


@dataclass(frozen=True)
class NormalizedSlice:
    """Canonical slice after channel scaling for downstream shard reduction."""

    canonical_key: tuple[str, str, int]
    shard_id: str
    roller_id: str
    sample_ts_ms: int
    features: tuple[float, float, float, float]
    target_peel: float
    raw_peel: float
    roller_weight: float
    recipe_version: int
