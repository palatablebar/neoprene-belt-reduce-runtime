"""Unit tests for peel_force_norm anchor-subtracted exact channel scaling."""

from __future__ import annotations

import random
import unittest

from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
)
from neoprene_belt_reduce.peel_force_norm import (
    NormSnapshot,
    NormVersionMismatchError,
    PeelForceNormService,
)


def _make_slices(values: list[float], offset: float = 0.0, version: int = 1):
    slicer = CalenderRollSliceService()
    readings = [
        CalenderReading(
            roller_line="CAL-LINE-01",
            belt_lot="CR-N1",
            gauge_seq=idx + 1,
            roller_id="TOP-NIP-A",
            sample_ts_ms=1000 + idx * 10,
            cord_tension_n=val + offset,
            compound_mooney=48.0 + 0.1 * idx,
            nip_gap_mm=1.45,
            roll_temp_c=78.0 + 0.2 * idx,
            peel_force_n_mm=18.0 + 0.05 * idx,
            recipe_version=version,
        )
        for idx, val in enumerate(values)
    ]
    return slicer.ingest_batch(readings).accepted


class TestPeelForceNorm(unittest.TestCase):
    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_vals = [1.25, 2.5, 3.75, 5.0, 6.25, 7.5]
        svc = PeelForceNormService(recipe_version=1)
        m_base = svc.compute_channel_moment("cord_tension_n", base_vals)
        m_shifted = svc.compute_channel_moment(
            "cord_tension_n", [v + 1_000_000_000.0 for v in base_vals]
        )
        self.assertAlmostEqual(m_base.std_value(), m_shifted.std_value(), places=10)
        self.assertAlmostEqual(
            m_shifted.mean_value() - 1_000_000_000.0, m_base.mean_value(), places=10
        )

    def test_zero_variance_channel_returns_safe_zero(self) -> None:
        slices = _make_slices([240.0, 240.0, 240.0, 240.0])
        svc = PeelForceNormService(recipe_version=1)
        snap = svc.fit_slices(slices)
        self.assertEqual(snap.channels["cord_tension_n"].std_value(), 0.0)
        normed = svc.transform_slices(slices, snapshot=snap)
        for row in normed:
            self.assertEqual(row.features[0], 0.0)
            self.assertEqual(row.features[2], 0.0)

    def test_empty_channel_returns_zero_without_error(self) -> None:
        svc = PeelForceNormService(recipe_version=1)
        empty_m = svc.compute_channel_moment("cord_tension_n", [])
        self.assertEqual(empty_m.count, 0)
        self.assertEqual(svc.scale_value(250.0, empty_m), 0.0)

    def test_parallel_moment_merge_is_commutative_and_associative(self) -> None:
        vals = [235.1, 242.7, 239.4, 248.8, 231.9, 244.2, 240.5, 237.3, 246.6]
        svc = PeelForceNormService(recipe_version=1)
        full = svc.compute_channel_moment("cord_tension_n", vals)

        parts = [
            svc.compute_channel_moment("cord_tension_n", vals[:2]),
            svc.compute_channel_moment("cord_tension_n", vals[2:5]),
            svc.compute_channel_moment("cord_tension_n", vals[5:]),
        ]
        merged_fwd = svc.merge_moments(svc.merge_moments(parts[0], parts[1]), parts[2])
        merged_rev = svc.merge_moments(parts[2], svc.merge_moments(parts[1], parts[0]))

        rng = random.Random(99)
        shuffled = list(vals)
        rng.shuffle(shuffled)
        shuf_m = svc.compute_channel_moment("cord_tension_n", shuffled)

        self.assertEqual(full, merged_fwd)
        self.assertEqual(full, merged_rev)
        self.assertEqual(full, shuf_m)

    def test_retract_slices_recovers_exact_remaining_moments(self) -> None:
        slices = _make_slices([230.0, 238.0, 245.0, 252.0, 260.0, 268.0])
        svc_all = PeelForceNormService(recipe_version=1)
        svc_all.fit_slices(slices[:4])
        svc_all.fit_slices(slices[4:])
        after_retract = svc_all.retract_slices(slices[4:])

        svc_keep = PeelForceNormService(recipe_version=1)
        expected = svc_keep.fit_slices(slices[:4])
        self.assertEqual(
            after_retract.channels["cord_tension_n"].mean_value(),
            expected.channels["cord_tension_n"].mean_value(),
        )
        self.assertEqual(
            after_retract.channels["cord_tension_n"].std_value(),
            expected.channels["cord_tension_n"].std_value(),
        )

    def test_version_mismatch_and_snapshot_roundtrip(self) -> None:
        slices_v1 = _make_slices([235.0, 245.0, 255.0], version=1)
        slices_v2 = _make_slices([235.0, 245.0, 255.0], version=2)
        svc = PeelForceNormService(recipe_version=1)
        snap = svc.fit_slices(slices_v1)
        with self.assertRaises(NormVersionMismatchError):
            svc.fit_slices(slices_v2)

        raw = snap.to_dict()
        restored = NormSnapshot.from_dict(raw)
        svc.reset_for_version(2)
        self.assertEqual(svc.recipe_version, 2)
        svc.restore_snapshot(restored)
        self.assertEqual(svc.recipe_version, 1)
        self.assertEqual(svc.export_snapshot(), snap)


if __name__ == "__main__":
    unittest.main()
