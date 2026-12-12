"""Contracts for exact fixed-point 10^12 scaled-integer shard digests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping

NUM_FEATURES: int = 4
REDUCE_SCALE: int = 10**12


class ShardVersionConflictError(ValueError):
    """Raised when merging or applying shard digests from different recipe versions."""


@dataclass(frozen=True)
class ToothShardDigest:
    """Exact fixed-point integer sufficient statistics for a calender belt shard."""

    shard_id: str
    recipe_version: int
    active_count: int
    weight_sum_fp: int
    feature_sums_fp: tuple[int, int, int, int]
    target_sum_fp: int
    feature_target_fp: tuple[int, int, int, int]
    gram_fp: tuple[int, ...]
    roller_totals: tuple[tuple[str, int, int, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "recipe_version": self.recipe_version,
            "active_count": self.active_count,
            "weight_sum_fp": str(self.weight_sum_fp),
            "feature_sums_fp": [str(v) for v in self.feature_sums_fp],
            "target_sum_fp": str(self.target_sum_fp),
            "feature_target_fp": [str(v) for v in self.feature_target_fp],
            "gram_fp": [str(v) for v in self.gram_fp],
            "roller_totals": [
                [rid, cnt, str(w_fp), str(p_fp)]
                for rid, cnt, w_fp, p_fp in self.roller_totals
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ToothShardDigest:
        f_sums = tuple(int(str(v)) for v in data["feature_sums_fp"])  # type: ignore[union-attr]
        ft_sums = tuple(int(str(v)) for v in data["feature_target_fp"])  # type: ignore[union-attr]
        gram = tuple(int(str(v)) for v in data["gram_fp"])  # type: ignore[union-attr]
        rollers = tuple(
            (str(r[0]), int(r[1]), int(str(r[2])), int(str(r[3])))
            for r in data["roller_totals"]  # type: ignore[union-attr]
        )
        return cls(
            shard_id=str(data["shard_id"]),
            recipe_version=int(data["recipe_version"]),
            active_count=int(data["active_count"]),
            weight_sum_fp=int(str(data["weight_sum_fp"])),
            feature_sums_fp=(f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            target_sum_fp=int(str(data["target_sum_fp"])),
            feature_target_fp=(ft_sums[0], ft_sums[1], ft_sums[2], ft_sums[3]),
            gram_fp=gram,
            roller_totals=rollers,
        )

    def content_hash(self) -> str:
        """Deterministic SHA-256 fingerprint over all numeric statistics."""
        payload = self.to_dict()
        payload.pop("shard_id", None)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ReducedSummary:
    """Human-readable deterministic summary derived from a fixed-point digest."""

    shard_id: str
    recipe_version: int
    active_count: int
    total_weight: float
    weighted_mean_peel: float
    weighted_feature_means: tuple[float, float, float, float]
    content_hash: str
