"""Six-mode parity engine, fault-injection replay suite, and streaming benchmark runner."""

from __future__ import annotations

import hashlib
import random
import time
import tracemalloc
from typing import Sequence

from neoprene_belt_reduce.belt_snapshot_db import (
    BeltSnapshotDbService,
    ConcurrencyConflictError,
    IdempotencyConflictError,
)
from neoprene_belt_reduce.calender_roll_slice import (
    CHANNEL_NAMES,
    CalenderReading,
    CalenderRollSliceService,
    CanonicalSlice,
    SliceFilterPolicy,
)
from neoprene_belt_reduce.delam_drift_fence import DelamDriftFenceService, DriftFenceConfig
from neoprene_belt_reduce.elastomer_grad_step import ElastomerGradStepService, GradStepConfig
from neoprene_belt_reduce.peel_force_norm import PeelForceNormService
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService

from .contracts import (
    BenchmarkReport,
    FaultReplayReport,
    FaultScenarioResult,
    ModeOutcome,
    SixModeParityReport,
)

_LINES = ("CAL-LINE-01", "CAL-LINE-02", "CAL-LINE-03")
_ROLLERS = ("TOP-NIP-A", "MID-CAL-B", "BOT-FRIC-C")


def generate_calender_dataset(
    num_items: int = 24,
    seed: int = 42,
    recipe_version: int = 1,
    base_ts_ms: int = 1_700_000_000_000,
    offset_shift: float = 0.0,
) -> tuple[CalenderReading, ...]:
    """Synthesize deterministic chloroprene timing belt calender sensor readings."""
    rng = random.Random(seed)
    items: list[CalenderReading] = []
    for idx in range(num_items):
        tension = round(240.0 + offset_shift + rng.uniform(-14.5, 14.5), 4)
        mooney = round(48.0 + rng.uniform(-3.2, 3.2), 4)
        nip_gap = round(1.45 + rng.uniform(-0.08, 0.08), 4)
        temp_c = round(78.5 + rng.uniform(-4.0, 4.0), 4)
        peel = round(
            18.4 + 0.04 * (tension - (240.0 + offset_shift)) - 0.25 * (mooney - 48.0)
            - 2.1 * (nip_gap - 1.45) + 0.08 * (temp_c - 78.5) + rng.uniform(-0.35, 0.35),
            4,
        )
        items.append(
            CalenderReading(
                _LINES[idx % 3], f"CR-2026-B{(idx // 12) + 1:02d}", idx + 1, _ROLLERS[idx % 3],
                base_ts_ms + idx * 250, tension, mooney, nip_gap, temp_c, peel,
                round(rng.uniform(0.8, 1.4), 4), False, False, recipe_version,
            )
        )
    return tuple(items)


class CalenderReplayKitService:
    """Executes parity audits, fault-injection replays, and bounded-memory benchmarks."""

    def __init__(
        self, grad_config: GradStepConfig | None = None, drift_config: DriftFenceConfig | None = None
    ) -> None:
        self._slicer = CalenderRollSliceService(default_num_shards=4)
        self._grad_cfg = grad_config or GradStepConfig()
        self._drift_cfg = drift_config or DriftFenceConfig()

    def _run_partitioned_mode(
        self, mode: str, chunks: Sequence[Sequence[CanonicalSlice]], ver: int
    ) -> ModeOutcome:
        norm = PeelForceNormService(recipe_version=ver)
        reducer = ToothShardReduceService(recipe_version=ver)
        grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=ver)
        drift = DelamDriftFenceService(config=self._drift_cfg, recipe_version=ver)
        for chunk in chunks:
            if chunk:
                norm.fit_slices(chunk)
        snap = norm.export_snapshot()
        digests = []
        for idx, chunk in enumerate(chunks):
            if not chunk:
                continue
            dig = reducer.reduce_slices(norm.transform_slices(chunk, snapshot=snap), f"{mode}-p-{idx:03d}", ver)
            digests.append(dig)
            grad.accumulate_digest(dig)
        merged = reducer.merge_digests(digests, merged_shard_id=f"{mode}-merged")
        summary, step, verdict = reducer.summarize_digest(merged), grad.commit_step(), drift.evaluate_digest(merged)
        return ModeOutcome(
            mode, merged.active_count, summary.content_hash, summary.weighted_mean_peel,
            step.weights, step.bias, verdict.drift_score,
            {ch: snap.channels[ch].mean_value() for ch in CHANNEL_NAMES},
            {ch: snap.channels[ch].std_value() for ch in CHANNEL_NAMES},
        )

    def run_six_mode_parity(
        self, readings: Sequence[CalenderReading] | None = None, micro_batch_size: int = 3, seed: int = 42
    ) -> SixModeParityReport:
        """Verify bit-identical outputs across six ingestion and batching topologies."""
        base = readings if readings is not None else generate_calender_dataset(24, seed=seed)
        if not base:
            raise ValueError("readings must be non-empty")
        ver, cutoff = base[0].recipe_version, max(r.sample_ts_ms for r in base)
        policy = SliceFilterPolicy(cutoff_ts_ms=cutoff, num_shards=4, allowed_recipe_version=ver)
        slices = self._slicer.ingest_batch(base, policy=policy).accepted
        shuffled_raw = list(base)
        random.Random(seed + 17).shuffle(shuffled_raw)
        shuf_slices = self._slicer.ingest_batch(shuffled_raw, policy=policy).accepted

        padded_raw = list(base) + [
            CalenderReading("CAL-LINE-02", "FUTURE-LOT", 9999, "MID-CAL-B", cutoff + 5000, 500.0, 70.0, 2.5, 110.0, 2.0, recipe_version=ver)
        ]
        for idx in range(4):
            padded_raw.insert(
                idx * 2,
                CalenderReading(
                    "CAL-LINE-01", "PAD-LOT", 9000 + idx, "TOP-NIP-A", cutoff - 10,
                    9999.0, 999.0, 9.9, 400.0, 0.01, is_padding=(idx % 2 == 0), is_splice=(idx % 2 == 1), recipe_version=ver,
                ),
            )
        pad_slices = self._slicer.ingest_batch(padded_raw, policy=policy).accepted
        mb = max(1, micro_batch_size)
        outcomes = {
            "single": self._run_partitioned_mode("single", self._slicer.partition_micro_batches(slices, 1), ver),
            "micro": self._run_partitioned_mode("micro", self._slicer.partition_micro_batches(slices, mb), ver),
            "full": self._run_partitioned_mode("full", (slices,), ver),
            "shuffled": self._run_partitioned_mode("shuffled", self._slicer.partition_micro_batches(shuf_slices, mb), ver),
            "sharded": self._run_partitioned_mode("sharded", list(self._slicer.partition_by_roller_line(slices).values()), ver),
            "padded": self._run_partitioned_mode("padded", (pad_slices,), ver),
        }
        ref = outcomes["full"]
        ref_key = (ref.digest_hash, ref.weights, ref.bias, ref.drift_score, ref.channel_means, ref.channel_stds)
        mismatches = tuple(
            f"{name}: parity mismatch"
            for name, out in sorted(outcomes.items())
            if (out.digest_hash, out.weights, out.bias, out.drift_score, out.channel_means, out.channel_stds) != ref_key
        )
        return SixModeParityReport(not mismatches, "full", ref.digest_hash, mismatches, outcomes)

    def run_fault_replay(self, seed: int = 42) -> FaultReplayReport:
        """Execute parity, idempotency, late retraction, rollback purge, and quarantine checks."""
        parity = self.run_six_mode_parity(seed=seed)
        scenarios = [FaultScenarioResult("six_mode_parity", parity.all_equal, f"hash={parity.reference_digest_hash[:16]}")]
        db = BeltSnapshotDbService(":memory:")
        try:
            g = db.ensure_genesis({"recipe_version": 1})
            da, db_hex = hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest()
            r1 = db.commit_submission("key-01", da, "shard-a", 6, {"v": 2}, expected_generation=g.generation)
            r2 = db.commit_submission("key-01", da, "shard-a", 6, {"v": 2})
            conflict_ok = False
            try:
                db.commit_submission("key-01", db_hex, "shard-a", 6, {"v": 3})
            except IdempotencyConflictError:
                conflict_ok = True
            scenarios.append(FaultScenarioResult(
                "idempotent_replay_and_conflict",
                r1.status == "committed" and r2.status == "duplicate_noop" and conflict_ok,
                f"first={r1.status} replay={r2.status} conflict={conflict_ok}",
            ))

            data = generate_calender_dataset(12, seed=seed + 3)
            slices = self._slicer.ingest_batch(data).accepted
            norm = PeelForceNormService(recipe_version=1)
            normed = norm.transform_slices(slices, snapshot=norm.fit_slices(slices))
            red = ToothShardReduceService(recipe_version=1)
            d1, d2 = red.reduce_slices(normed[:6], "shard-keep"), red.reduce_slices(normed[6:], "shard-late")
            red.register_shard(d1)
            red.register_shard(d2)
            red.revoke_shard("shard-late")
            scenarios.append(FaultScenarioResult(
                "late_roller_retraction_exact",
                red.active_digest.content_hash() == d1.content_hash(),
                f"remaining={red.active_digest.active_count}",
            ))

            grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=1)
            v1_opt = grad.export_snapshot()
            grad.accumulate_digest(d1)
            rb = db.rollback_to_version(1, expected_generation=r1.generation)
            grad.restore_snapshot(v1_opt)
            stale_blocked = False
            try:
                db.commit_submission("key-stale", db_hex, "shard-x", 1, {"v": 9}, expected_generation=g.generation)
            except ConcurrencyConflictError:
                stale_blocked = True
            scenarios.append(FaultScenarioResult(
                "rollback_pending_purge_and_fence",
                grad.pending_samples == 0 and rb.new_generation > r1.generation and stale_blocked,
                f"pending={grad.pending_samples} new_gen={rb.new_generation}",
            ))

            outliers = list(data) + [
                CalenderReading("CAL-LINE-03", "CR-OUT", 500 + i, "OUTLIER-ROLL-Z", 1_700_000_100_000 + i * 100, 240.0, 48.0, 1.45, 78.5, 3.2)
                for i in range(3)
            ]
            o_sl = self._slicer.ingest_batch(outliers).accepted
            o_norm = PeelForceNormService(recipe_version=1)
            o_dig = ToothShardReduceService(recipe_version=1).reduce_slices(
                o_norm.transform_slices(o_sl, snapshot=o_norm.fit_slices(o_sl)), "outlier-mix"
            )
            verdict = DelamDriftFenceService(config=self._drift_cfg, recipe_version=1).evaluate_digest(o_dig)
            q_ok = (
                "OUTLIER-ROLL-Z" in verdict.quarantined_rollers
                and "OUTLIER-ROLL-Z" not in verdict.active_weights
                and abs(sum(verdict.active_weights.values()) - 1.0) < 1e-6
            )
            scenarios.append(FaultScenarioResult("outlier_roller_quarantine", q_ok, f"quarantined={list(verdict.quarantined_rollers)}"))
        finally:
            db.close()
        return FaultReplayReport(all(s.passed for s in scenarios), tuple(scenarios))

    def run_benchmark(self, items: int = 400, batches: int = 20, seed: int = 42) -> BenchmarkReport:
        """Benchmark streaming micro-batch throughput, P95 latency, and peak memory."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        per_batch = max(1, items // batches)
        norm, reducer = PeelForceNormService(1), ToothShardReduceService(1)
        grad = ElastomerGradStepService(config=self._grad_cfg, recipe_version=1)
        drift = DelamDriftFenceService(config=self._drift_cfg, recipe_version=1)

        latencies_ms, processed = [], 0
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        for b_idx in range(batches):
            count = items - processed if b_idx == batches - 1 else min(per_batch, items - processed)
            if count <= 0:
                break
            batch = generate_calender_dataset(count, seed=seed + b_idx, base_ts_ms=1_700_000_000_000 + b_idx * 100_000)
            t0 = time.perf_counter()
            sliced = self._slicer.ingest_batch(batch).accepted
            dig = reducer.reduce_slices(norm.transform_slices(sliced, snapshot=norm.fit_slices(sliced)), f"bench-{b_idx:04d}")
            reducer.register_shard(dig)
            grad.accumulate_digest(dig)
            grad.commit_step()
            drift.evaluate_digest(dig)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            processed += count

        total_ms = max((time.perf_counter() - t_start) * 1000.0, 1e-6)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        ordered = sorted(latencies_ms)
        p95_idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
        return BenchmarkReport(
            processed, len(latencies_ms), round(total_ms, 3),
            round(processed / (total_ms / 1000.0), 2), round(ordered[p95_idx], 3),
            round(peak_bytes / 1024.0, 2), reducer.active_digest.content_hash(),
        )
