"""Exact 10^12 fixed-point integer shard summation, merge, and retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Mapping, Sequence

from neoprene_belt_reduce.peel_force_norm.contracts import NormalizedSlice

from .contracts import (
    NUM_FEATURES,
    REDUCE_SCALE,
    ReducedSummary,
    ShardVersionConflictError,
    ToothShardDigest,
)

_SCALE_DEC = Decimal(REDUCE_SCALE)
_QUANT_DEC = Decimal("0.000000000001")


def _dec_to_fp(value: Decimal) -> int:
    return int((value * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _quant_float(value: Decimal) -> float:
    return float(value.quantize(_QUANT_DEC, rounding=ROUND_HALF_EVEN))


def empty_digest(shard_id: str, recipe_version: int) -> ToothShardDigest:
    """Create a zero-initialized fixed-point shard digest."""
    return ToothShardDigest(
        shard_id=shard_id,
        recipe_version=recipe_version,
        active_count=0,
        weight_sum_fp=0,
        feature_sums_fp=(0, 0, 0, 0),
        target_sum_fp=0,
        feature_target_fp=(0, 0, 0, 0),
        gram_fp=(0,) * (NUM_FEATURES * NUM_FEATURES),
        roller_totals=(),
    )


class ToothShardReduceService:
    """Performs exact commutative/associative integer reduction and retraction."""

    def __init__(self, recipe_version: int = 1) -> None:
        self._recipe_version = recipe_version
        self._global_digest: ToothShardDigest = empty_digest("global", recipe_version)
        self._shard_digests: dict[str, ToothShardDigest] = {}

    @property
    def recipe_version(self) -> int:
        return self._recipe_version

    @property
    def active_digest(self) -> ToothShardDigest:
        return self._global_digest

    def reduce_slices(
        self,
        slices: Sequence[NormalizedSlice],
        shard_id: str = "batch",
        recipe_version: int | None = None,
    ) -> ToothShardDigest:
        """Reduce normalized belt slices into exact 10^12 scaled integer totals."""
        version = self._recipe_version if recipe_version is None else recipe_version
        if not slices:
            return empty_digest(shard_id, version)

        active_count, weight_sum_fp, target_sum_fp = 0, 0, 0
        f_sums, ft_sums = [0, 0, 0, 0], [0, 0, 0, 0]
        gram = [0] * (NUM_FEATURES * NUM_FEATURES)
        roller_map: dict[str, list[int]] = {}

        for sl in slices:
            if sl.recipe_version != version:
                raise ShardVersionConflictError(
                    f"Slice recipe version {sl.recipe_version} != reducer version {version}"
                )
            w_dec, y_dec = Decimal(str(sl.roller_weight)), Decimal(str(sl.target_peel))
            x_decs = [Decimal(str(v)) for v in sl.features]
            w_fp, wy_fp = _dec_to_fp(w_dec), _dec_to_fp(w_dec * y_dec)
            active_count += 1
            weight_sum_fp += w_fp
            target_sum_fp += wy_fp

            for j in range(NUM_FEATURES):
                f_sums[j] += _dec_to_fp(w_dec * x_decs[j])
                ft_sums[j] += _dec_to_fp(w_dec * x_decs[j] * y_dec)
                off = j * NUM_FEATURES
                for k in range(NUM_FEATURES):
                    gram[off + k] += _dec_to_fp(w_dec * x_decs[j] * x_decs[k])

            bucket = roller_map.setdefault(sl.roller_id, [0, 0, 0])
            bucket[0] += 1
            bucket[1] += w_fp
            bucket[2] += wy_fp

        rollers = tuple((rid, v[0], v[1], v[2]) for rid, v in sorted(roller_map.items()))
        return ToothShardDigest(
            shard_id, version, active_count, weight_sum_fp,
            (f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            target_sum_fp,
            (ft_sums[0], ft_sums[1], ft_sums[2], ft_sums[3]),
            tuple(gram), rollers,
        )

    def merge_digests(
        self, digests: Iterable[ToothShardDigest], merged_shard_id: str = "merged"
    ) -> ToothShardDigest:
        """Merge arbitrary shard digests with exact integer commutativity."""
        items = list(digests)
        if not items:
            return empty_digest(merged_shard_id, self._recipe_version)

        version = items[0].recipe_version
        active_count, weight_sum_fp, target_sum_fp = 0, 0, 0
        f_sums, ft_sums = [0, 0, 0, 0], [0, 0, 0, 0]
        gram = [0] * (NUM_FEATURES * NUM_FEATURES)
        roller_map: dict[str, list[int]] = {}

        for dig in items:
            if dig.recipe_version != version:
                raise ShardVersionConflictError(
                    f"Digest version {dig.recipe_version} conflicts with {version}"
                )
            active_count += dig.active_count
            weight_sum_fp += dig.weight_sum_fp
            target_sum_fp += dig.target_sum_fp
            for j in range(NUM_FEATURES):
                f_sums[j] += dig.feature_sums_fp[j]
                ft_sums[j] += dig.feature_target_fp[j]
            for idx in range(NUM_FEATURES * NUM_FEATURES):
                gram[idx] += dig.gram_fp[idx]
            for rid, cnt, w_fp, p_fp in dig.roller_totals:
                b = roller_map.setdefault(rid, [0, 0, 0])
                b[0] += cnt
                b[1] += w_fp
                b[2] += p_fp

        rollers = tuple((rid, v[0], v[1], v[2]) for rid, v in sorted(roller_map.items()) if v[0] > 0)
        return ToothShardDigest(
            merged_shard_id, version, active_count, weight_sum_fp,
            (f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            target_sum_fp,
            (ft_sums[0], ft_sums[1], ft_sums[2], ft_sums[3]),
            tuple(gram), rollers,
        )

    def retract_digest(
        self, base: ToothShardDigest, revoked: ToothShardDigest, shard_id: str | None = None
    ) -> ToothShardDigest:
        """Subtract a late-revoked roller shard delta exactly in integer units."""
        if base.recipe_version != revoked.recipe_version:
            raise ShardVersionConflictError(
                f"Cannot retract version {revoked.recipe_version} from {base.recipe_version}"
            )
        out_id = base.shard_id if shard_id is None else shard_id
        rem_count = base.active_count - revoked.active_count
        if rem_count <= 0:
            return empty_digest(out_id, base.recipe_version)

        f_sums = tuple(base.feature_sums_fp[j] - revoked.feature_sums_fp[j] for j in range(NUM_FEATURES))
        ft_sums = tuple(base.feature_target_fp[j] - revoked.feature_target_fp[j] for j in range(NUM_FEATURES))
        gram = tuple(base.gram_fp[i] - revoked.gram_fp[i] for i in range(NUM_FEATURES * NUM_FEATURES))
        roller_map = {rid: [cnt, w_fp, p_fp] for rid, cnt, w_fp, p_fp in base.roller_totals}
        for rid, cnt, w_fp, p_fp in revoked.roller_totals:
            if rid in roller_map:
                roller_map[rid][0] -= cnt
                roller_map[rid][1] -= w_fp
                roller_map[rid][2] -= p_fp

        rollers = tuple((rid, v[0], v[1], v[2]) for rid, v in sorted(roller_map.items()) if v[0] > 0)
        return ToothShardDigest(
            out_id, base.recipe_version, rem_count, base.weight_sum_fp - revoked.weight_sum_fp,
            (f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            base.target_sum_fp - revoked.target_sum_fp,
            (ft_sums[0], ft_sums[1], ft_sums[2], ft_sums[3]),
            gram, rollers,
        )

    def summarize_digest(self, digest: ToothShardDigest) -> ReducedSummary:
        """Convert fixed-point integer digest into quantized floating-point metrics."""
        if digest.active_count <= 0 or digest.weight_sum_fp <= 0:
            return ReducedSummary(
                digest.shard_id, digest.recipe_version, 0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), digest.content_hash()
            )
        w_dec = Decimal(digest.weight_sum_fp)
        feat_means = tuple(_quant_float(Decimal(digest.feature_sums_fp[j]) / w_dec) for j in range(NUM_FEATURES))
        return ReducedSummary(
            digest.shard_id,
            digest.recipe_version,
            digest.active_count,
            _quant_float(w_dec / _SCALE_DEC),
            _quant_float(Decimal(digest.target_sum_fp) / w_dec),
            (feat_means[0], feat_means[1], feat_means[2], feat_means[3]),
            digest.content_hash(),
        )

    def register_shard(self, digest: ToothShardDigest) -> ToothShardDigest:
        if digest.recipe_version != self._recipe_version:
            raise ShardVersionConflictError(
                f"Shard version {digest.recipe_version} != active {self._recipe_version}"
            )
        self._shard_digests[digest.shard_id] = digest
        self._global_digest = self.merge_digests(self._shard_digests.values(), merged_shard_id="global")
        return self._global_digest

    def revoke_shard(self, shard_id: str) -> ToothShardDigest | None:
        removed = self._shard_digests.pop(shard_id, None)
        if removed is None:
            return None
        self._global_digest = self.retract_digest(self._global_digest, removed, shard_id="global")
        return removed

    def export_state(self) -> dict[str, object]:
        return {
            "recipe_version": self._recipe_version,
            "global_digest": self._global_digest.to_dict(),
            "shards": {sid: dig.to_dict() for sid, dig in sorted(self._shard_digests.items())},
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        self._recipe_version = int(state["recipe_version"])
        raw_shards = state["shards"]
        assert isinstance(raw_shards, Mapping)
        self._shard_digests = {str(sid): ToothShardDigest.from_dict(dig) for sid, dig in raw_shards.items()}
        self._global_digest = ToothShardDigest.from_dict(state["global_digest"])  # type: ignore[arg-type]

    def reset_for_version(self, new_version: int) -> None:
        self._recipe_version = new_version
        self._shard_digests.clear()
        self._global_digest = empty_digest("global", new_version)
