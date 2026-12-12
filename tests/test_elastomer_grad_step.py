"""Unit tests for elastomer_grad_step micro-batch gradient accumulation and rollback purge."""

from __future__ import annotations

import unittest

from neoprene_belt_reduce.calender_replay_kit import generate_calender_dataset
from neoprene_belt_reduce.calender_roll_slice import CalenderRollSliceService
from neoprene_belt_reduce.elastomer_grad_step import (
    ElastomerGradStepService,
    EpochFenceError,
    GradStepConfig,
)
from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService


def _normed_batch(num_items: int = 12, seed: int = 5, version: int = 1):
    raw = generate_calender_dataset(num_items=num_items, seed=seed, recipe_version=version)
    slices = CalenderRollSliceService().ingest_batch(raw).accepted
    norm = PeelForceNormService(recipe_version=version)
    snap = norm.fit_slices(slices)
    return norm.transform_slices(slices, snapshot=snap)


class TestElastomerGradStep(unittest.TestCase):
    def test_single_micro_full_gradient_step_bit_identical(self) -> None:
        normed = _normed_batch(12, seed=31)
        reducer = ToothShardReduceService(recipe_version=1)
        cfg = GradStepConfig(learning_rate=0.04, grad_clip_abs=2.0)

        opt_full = ElastomerGradStepService(config=cfg, recipe_version=1)
        opt_full.accumulate_digest(reducer.reduce_slices(normed, shard_id="full"))
        res_full = opt_full.commit_step()

        opt_micro = ElastomerGradStepService(config=cfg, recipe_version=1)
        for idx in range(0, len(normed), 3):
            opt_micro.accumulate_digest(
                reducer.reduce_slices(normed[idx : idx + 3], shard_id=f"m-{idx}")
            )
        res_micro = opt_micro.commit_step()

        opt_single = ElastomerGradStepService(config=cfg, recipe_version=1)
        for idx, sl in enumerate(normed):
            opt_single.accumulate_digest(reducer.reduce_slices([sl], shard_id=f"s-{idx}"))
        res_single = opt_single.commit_step()

        self.assertEqual(res_full.weights, res_micro.weights)
        self.assertEqual(res_full.weights, res_single.weights)
        self.assertEqual(res_full.bias, res_micro.bias)
        self.assertEqual(res_full.bias, res_single.bias)

    def test_per_feature_gradient_clamping_bounds_extreme_residuals(self) -> None:
        normed = _normed_batch(6, seed=37)
        reducer = ToothShardReduceService(recipe_version=1)
        dig = reducer.reduce_slices(normed, shard_id="clip-test")
        cfg = GradStepConfig(learning_rate=0.05, grad_clip_abs=0.5)
        opt = ElastomerGradStepService(config=cfg, recipe_version=1)
        opt.accumulate_digest(dig)
        step = opt.commit_step()
        self.assertTrue(any(step.clipped_flags))
        self.assertLessEqual(abs(step.clamped_bias_grad), 0.5)
        for g in step.clamped_grads:
            self.assertLessEqual(abs(g), 0.5)

    def test_epoch_fence_rejects_stale_digest(self) -> None:
        normed_v2 = _normed_batch(4, seed=41, version=2)
        dig_v2 = ToothShardReduceService(recipe_version=2).reduce_slices(
            normed_v2, shard_id="future", recipe_version=2
        )
        opt = ElastomerGradStepService(recipe_version=1)
        with self.assertRaises(EpochFenceError):
            opt.accumulate_digest(dig_v2)

    def test_restore_snapshot_purges_uncommitted_pending_gradients(self) -> None:
        normed = _normed_batch(8, seed=43)
        reducer = ToothShardReduceService(recipe_version=1)
        d1 = reducer.reduce_slices(normed[:4], shard_id="s1")
        d2 = reducer.reduce_slices(normed[4:], shard_id="s2")

        opt = ElastomerGradStepService(recipe_version=1)
        opt.accumulate_digest(d1)
        opt.commit_step()
        saved = opt.export_snapshot()

        opt.accumulate_digest(d2)
        self.assertEqual(opt.pending_samples, 4)
        opt.restore_snapshot(saved)
        self.assertEqual(opt.pending_samples, 0)
        self.assertEqual(opt.pending_shards, ())
        self.assertEqual(opt.export_snapshot(), saved)

    def test_empty_commit_is_noop(self) -> None:
        opt = ElastomerGradStepService(recipe_version=1)
        res = opt.commit_step()
        self.assertEqual(res.consumed_samples, 0)
        self.assertEqual(res.step_count, 0)
        self.assertEqual(res.weights, (0.0, 0.0, 0.0, 0.0))

    def test_predict_peel_and_reset_for_version(self) -> None:
        opt = ElastomerGradStepService(
            recipe_version=1,
            initial_weights=(0.5, -0.25, 0.1, 0.2),
            initial_bias=18.0,
        )
        pred = opt.predict_peel((2.0, 4.0, 0.0, 1.0))
        self.assertAlmostEqual(pred, 18.2, places=6)
        snap = opt.reset_for_version(3)
        self.assertEqual(snap.recipe_version, 3)
        self.assertEqual(snap.weights, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(snap.bias, 0.0)


if __name__ == "__main__":
    unittest.main()
