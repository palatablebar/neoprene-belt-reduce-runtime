"""Unit tests for tooth_shard_reduce fixed-point 10^12 integer shard summation."""

from __future__ import annotations

import random
import unittest

from neoprene_belt_reduce.calender_replay_kit import generate_calender_dataset
from neoprene_belt_reduce.calender_roll_slice import CalenderRollSliceService
from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
from neoprene_belt_reduce.tooth_shard_reduce import (
    ShardVersionConflictError,
    ToothShardDigest,
    ToothShardReduceService,
)


def _build_normed(num_items: int = 12, seed: int = 7, version: int = 1):
    raw = generate_calender_dataset(num_items=num_items, seed=seed, recipe_version=version)
    slicer = CalenderRollSliceService()
    slices = slicer.ingest_batch(raw).accepted
    norm = PeelForceNormService(recipe_version=version)
    snap = norm.fit_slices(slices)
    return norm.transform_slices(slices, snapshot=snap)


class TestToothShardReduce(unittest.TestCase):
    def test_single_micro_full_and_shuffled_digests_bit_identical(self) -> None:
        normed = _build_normed(12, seed=11)
        svc = ToothShardReduceService(recipe_version=1)

        full = svc.reduce_slices(normed, shard_id="full")
        singles = [svc.reduce_slices([sl], shard_id=f"s-{i}") for i, sl in enumerate(normed)]
        merged_single = svc.merge_digests(singles, merged_shard_id="single")

        micros = [
            svc.reduce_slices(normed[i : i + 3], shard_id=f"m-{i}")
            for i in range(0, len(normed), 3)
        ]
        merged_micro = svc.merge_digests(micros, merged_shard_id="micro")

        rng = random.Random(101)
        shuf = list(normed)
        rng.shuffle(shuf)
        shuffled = svc.reduce_slices(shuf, shard_id="shuffled")

        self.assertEqual(full.content_hash(), merged_single.content_hash())
        self.assertEqual(full.content_hash(), merged_micro.content_hash())
        self.assertEqual(full.content_hash(), shuffled.content_hash())

    def test_multi_shard_merge_order_invariance(self) -> None:
        normed = _build_normed(15, seed=19)
        svc = ToothShardReduceService(recipe_version=1)
        d1 = svc.reduce_slices(normed[:5], shard_id="line-a")
        d2 = svc.reduce_slices(normed[5:10], shard_id="line-b")
        d3 = svc.reduce_slices(normed[10:], shard_id="line-c")

        m_abc = svc.merge_digests([d1, d2, d3])
        m_cba = svc.merge_digests([d3, d2, d1])
        m_tree = svc.merge_digests([svc.merge_digests([d2, d1]), d3])
        self.assertEqual(m_abc.content_hash(), m_cba.content_hash())
        self.assertEqual(m_abc.content_hash(), m_tree.content_hash())

    def test_late_roller_shard_retraction_exact_delta(self) -> None:
        normed = _build_normed(12, seed=23)
        svc = ToothShardReduceService(recipe_version=1)
        d_keep = svc.reduce_slices(normed[:8], shard_id="keep")
        d_late = svc.reduce_slices(normed[8:], shard_id="late")
        svc.register_shard(d_keep)
        svc.register_shard(d_late)
        self.assertEqual(svc.active_digest.active_count, 12)

        removed = svc.revoke_shard("late")
        self.assertIsNotNone(removed)
        self.assertEqual(svc.active_digest.active_count, 8)
        self.assertEqual(svc.active_digest.content_hash(), d_keep.content_hash())

    def test_empty_digest_summary_safe(self) -> None:
        svc = ToothShardReduceService(recipe_version=1)
        empty = svc.reduce_slices([], shard_id="empty")
        summary = svc.summarize_digest(empty)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.weighted_mean_peel, 0.0)
        self.assertEqual(summary.weighted_feature_means, (0.0, 0.0, 0.0, 0.0))

    def test_version_conflict_raises(self) -> None:
        normed_v1 = _build_normed(4, seed=3, version=1)
        normed_v2 = _build_normed(4, seed=4, version=2)
        svc = ToothShardReduceService(recipe_version=1)
        d1 = svc.reduce_slices(normed_v1, shard_id="v1", recipe_version=1)
        d2 = svc.reduce_slices(normed_v2, shard_id="v2", recipe_version=2)
        with self.assertRaises(ShardVersionConflictError):
            svc.merge_digests([d1, d2])
        with self.assertRaises(ShardVersionConflictError):
            svc.register_shard(d2)

    def test_state_export_restore_and_digest_roundtrip(self) -> None:
        normed = _build_normed(8, seed=29)
        svc = ToothShardReduceService(recipe_version=1)
        d1 = svc.reduce_slices(normed[:4], shard_id="s1")
        d2 = svc.reduce_slices(normed[4:], shard_id="s2")
        svc.register_shard(d1)
        saved = svc.export_state()
        svc.register_shard(d2)
        self.assertEqual(svc.active_digest.active_count, 8)

        svc.restore_state(saved)
        self.assertEqual(svc.active_digest.active_count, 4)
        self.assertEqual(ToothShardDigest.from_dict(d1.to_dict()), d1)


if __name__ == "__main__":
    unittest.main()
