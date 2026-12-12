"""Two-pass anchor-subtracted channel scaling with exact integer moment merging."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Sequence

from neoprene_belt_reduce.calender_roll_slice.contracts import (
    CHANNEL_NAMES,
    FEATURE_CHANNELS,
    CanonicalSlice,
)

from .contracts import (
    FIXED_SCALE,
    ChannelMomentState,
    NormalizedSlice,
    NormSnapshot,
    NormVersionMismatchError,
)

_SCALE_DEC = Decimal(FIXED_SCALE)
_QUANT_DEC = Decimal("0.000000000001")


def float_to_fp(value: float, scale: int = FIXED_SCALE) -> int:
    """Convert a finite real number into an exact scaled integer micro-unit."""
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Expected finite real value, got {value!r}")
    return int((Decimal(str(float(value))) * Decimal(scale)).to_integral_value(rounding=ROUND_HALF_EVEN))


def _reanchor_moment(state: ChannelMomentState, new_anchor: int) -> tuple[int, int]:
    """Shift exact integer first and second moments to a new anchor point."""
    if state.count <= 0:
        return (0, 0)
    shift = state.anchor_fp - new_anchor
    if shift == 0:
        return (state.sum_delta_fp, state.sum_sq_delta_fp)
    s1 = state.sum_delta_fp + state.count * shift
    s2 = state.sum_sq_delta_fp + 2 * shift * state.sum_delta_fp + state.count * shift * shift
    return (s1, s2)


class PeelForceNormService:
    """Computes shift-invariant, partition-invariant channel scaling for calender data."""

    def __init__(self, recipe_version: int = 1, min_std: float = 1e-9) -> None:
        if min_std <= 0.0 or not math.isfinite(min_std):
            raise ValueError("min_std must be positive and finite")
        self._recipe_version = recipe_version
        self._min_std = float(min_std)
        self._channels: dict[str, ChannelMomentState] = self._empty_channels(recipe_version)

    @staticmethod
    def _empty_channels(recipe_version: int) -> dict[str, ChannelMomentState]:
        return {name: ChannelMomentState(name, 0, 0, 0, 0, recipe_version) for name in CHANNEL_NAMES}

    @property
    def recipe_version(self) -> int:
        return self._recipe_version

    @property
    def min_std(self) -> float:
        return self._min_std

    def compute_channel_moment(
        self, channel: str, values: Sequence[float], recipe_version: int | None = None
    ) -> ChannelMomentState:
        """Compute exact two-pass anchor-subtracted integer moments for one channel."""
        version = self._recipe_version if recipe_version is None else recipe_version
        if not values:
            return ChannelMomentState(channel, 0, 0, 0, 0, version)
        scaled = [float_to_fp(v) for v in values]
        anchor_fp = min(scaled)
        deltas = [x - anchor_fp for x in scaled]
        return ChannelMomentState(channel, len(scaled), anchor_fp, sum(deltas), sum(d * d for d in deltas), version)

    def merge_moments(self, left: ChannelMomentState, right: ChannelMomentState) -> ChannelMomentState:
        """Associatively and commutatively combine two exact moment states."""
        if left.channel != right.channel:
            raise ValueError(f"Channel mismatch: {left.channel} vs {right.channel}")
        if left.recipe_version != right.recipe_version:
            raise NormVersionMismatchError(
                f"Cannot merge moment version {left.recipe_version} with {right.recipe_version}"
            )
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        common = min(left.anchor_fp, right.anchor_fp)
        s1_l, s2_l = _reanchor_moment(left, common)
        s1_r, s2_r = _reanchor_moment(right, common)
        return ChannelMomentState(
            left.channel, left.count + right.count, common, s1_l + s1_r, s2_l + s2_r, left.recipe_version
        )

    def retract_moment(self, base: ChannelMomentState, removed: ChannelMomentState) -> ChannelMomentState:
        """Subtract a revoked shard's exact moments from an accumulated moment state."""
        if base.channel != removed.channel:
            raise ValueError(f"Channel mismatch: {base.channel} vs {removed.channel}")
        if removed.count == 0:
            return base
        if removed.count >= base.count:
            return ChannelMomentState(base.channel, 0, 0, 0, 0, base.recipe_version)
        common = min(base.anchor_fp, removed.anchor_fp)
        s1_b, s2_b = _reanchor_moment(base, common)
        s1_r, s2_r = _reanchor_moment(removed, common)
        return ChannelMomentState(
            base.channel, base.count - removed.count, common, s1_b - s1_r, max(0, s2_b - s2_r), base.recipe_version
        )

    def build_batch_snapshot(
        self, slices: Sequence[CanonicalSlice], recipe_version: int | None = None
    ) -> NormSnapshot:
        """Build a standalone two-pass snapshot from a sequence of canonical slices."""
        version = self._recipe_version if recipe_version is None else recipe_version
        for sl in slices:
            if sl.recipe_version != version:
                raise NormVersionMismatchError(f"Slice version {sl.recipe_version} != active {version}")
        channels = {
            name: self.compute_channel_moment(name, [getattr(sl, name) for sl in slices], version)
            for name in CHANNEL_NAMES
        }
        return NormSnapshot(recipe_version=version, min_std=self._min_std, channels=channels)

    def fit_slices(self, slices: Sequence[CanonicalSlice]) -> NormSnapshot:
        """Merge a batch of slices into the active channel moment accumulator."""
        batch_snap = self.build_batch_snapshot(slices, recipe_version=self._recipe_version)
        for name in CHANNEL_NAMES:
            self._channels[name] = self.merge_moments(self._channels[name], batch_snap.channels[name])
        return self.export_snapshot()

    def retract_slices(self, slices: Sequence[CanonicalSlice]) -> NormSnapshot:
        """Remove previously accumulated slices during late shard retraction."""
        batch_snap = self.build_batch_snapshot(slices, recipe_version=self._recipe_version)
        for name in CHANNEL_NAMES:
            self._channels[name] = self.retract_moment(self._channels[name], batch_snap.channels[name])
        return self.export_snapshot()

    def scale_value(self, value: float, moment: ChannelMomentState) -> float:
        """Scale a single reading with zero-variance and empty-channel protection."""
        if moment.count <= 0:
            return 0.0
        std_dec = moment.std_decimal()
        if std_dec < Decimal(str(self._min_std)):
            return 0.0
        val_dec = Decimal(float_to_fp(value)) / _SCALE_DEC
        return float(((val_dec - moment.mean_decimal()) / std_dec).quantize(_QUANT_DEC, rounding=ROUND_HALF_EVEN))

    def transform_slices(
        self, slices: Iterable[CanonicalSlice], snapshot: NormSnapshot | None = None
    ) -> tuple[NormalizedSlice, ...]:
        """Scale feature channels of each canonical slice deterministically."""
        snap = snapshot or self.export_snapshot()
        normalized: list[NormalizedSlice] = []
        for sl in slices:
            if sl.recipe_version != snap.recipe_version:
                raise NormVersionMismatchError(
                    f"Slice version {sl.recipe_version} != snapshot version {snap.recipe_version}"
                )
            feats = tuple(self.scale_value(getattr(sl, ch), snap.channels[ch]) for ch in FEATURE_CHANNELS)
            normalized.append(
                NormalizedSlice(
                    sl.canonical_key, sl.shard_id, sl.roller_id, sl.sample_ts_ms,
                    (feats[0], feats[1], feats[2], feats[3]),
                    sl.peel_force_n_mm, sl.peel_force_n_mm, sl.roller_weight, sl.recipe_version,
                )
            )
        return tuple(normalized)

    def export_snapshot(self) -> NormSnapshot:
        return NormSnapshot(self._recipe_version, self._min_std, dict(self._channels))

    def restore_snapshot(self, snapshot: NormSnapshot) -> None:
        self._recipe_version = snapshot.recipe_version
        self._min_std = snapshot.min_std
        self._channels = {name: snapshot.channels[name] for name in CHANNEL_NAMES}

    def reset_for_version(self, new_version: int) -> NormSnapshot:
        self._recipe_version = new_version
        self._channels = self._empty_channels(new_version)
        return self.export_snapshot()
