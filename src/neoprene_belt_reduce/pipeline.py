"""End-to-end orchestration pipeline propagating version state and rollbacks."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Mapping, Sequence

from neoprene_belt_reduce.belt_snapshot_db import (
    BeltSnapshotDbService,
    ConcurrencyConflictError,
)
from neoprene_belt_reduce.calender_roll_slice import (
    CalenderReading,
    CalenderRollSliceService,
    CanonicalSlice,
    SliceFilterPolicy,
)
from neoprene_belt_reduce.delam_drift_fence import (
    DelamDriftFenceService,
    DriftFenceConfig,
    DriftSnapshot,
)
from neoprene_belt_reduce.elastomer_grad_step import (
    ElastomerGradStepService,
    GradStepConfig,
    OptimizerSnapshot,
)
from neoprene_belt_reduce.peel_force_norm import NormSnapshot, PeelForceNormService
from neoprene_belt_reduce.tooth_shard_reduce import ToothShardReduceService

DEFAULT_CONFIG: dict[str, object] = {
    "min_channel_std": 1e-9,
    "nip_gap_min_mm": 0.5,
    "nip_gap_max_mm": 3.0,
    "learning_rate": 0.05,
    "l2_penalty": 0.001,
    "diag_beta": 0.9,
    "diag_eps": 1e-8,
    "grad_clip_abs": 2.5,
    "quarantine_z_limit": 3.5,
    "drift_alert_threshold": 0.65,
    "default_recipe_tag": "CR-TOOTH-STD-V1",
}


def load_pipeline_config(config_path: str | Path | None = None) -> dict[str, object]:
    """Load default JSON configuration with safe built-in fallbacks."""
    merged = dict(DEFAULT_CONFIG)
    target = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            merged.update(loaded)
    return merged


def _readings_payload_digest(readings: Sequence[CalenderReading], cutoff_ts_ms: int | None) -> str:
    rows = [
        [
            r.roller_line, r.belt_lot, r.gauge_seq, r.roller_id, r.sample_ts_ms,
            r.cord_tension_n, r.compound_mooney, r.nip_gap_mm, r.roll_temp_c,
            r.peel_force_n_mm, r.roller_weight, r.is_splice, r.is_padding, r.recipe_version,
        ]
        for r in readings
    ]
    raw = json.dumps({"cutoff_ts_ms": cutoff_ts_ms, "readings": rows}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class CalenderPipeline:
    """Coordinates intake, scaling, exact reduction, gradient updates, drift, and WAL snapshots."""

    def __init__(
        self, db_path: str = ":memory:", config_path: str | Path | None = None, recipe_version: int = 1
    ) -> None:
        cfg = load_pipeline_config(config_path)
        self._lock = threading.RLock()
        self._recipe_tag = str(cfg["default_recipe_tag"])
        self._slicer = CalenderRollSliceService(default_num_shards=4)
        self._norm = PeelForceNormService(recipe_version=recipe_version, min_std=float(cfg["min_channel_std"]))
        self._reducer = ToothShardReduceService(recipe_version=recipe_version)
        self._grad = ElastomerGradStepService(
            config=GradStepConfig(
                float(cfg["learning_rate"]), float(cfg["l2_penalty"]), float(cfg["diag_beta"]),
                float(cfg["diag_eps"]), float(cfg["grad_clip_abs"]),
            ),
            recipe_version=recipe_version,
        )
        self._drift = DelamDriftFenceService(
            config=DriftFenceConfig(float(cfg["quarantine_z_limit"]), float(cfg["drift_alert_threshold"])),
            recipe_version=recipe_version,
        )
        self._db = BeltSnapshotDbService(db_path=db_path)
        # Retained raw slices support exact in-memory shard retraction; they are NOT
        # part of the durable snapshot because the reducer's exact 10^12 integer
        # sufficient statistics already reconstruct the committed digest on rollback.
        self._shard_slices: dict[str, tuple[CanonicalSlice, ...]] = {}
        # Belt lot -> calibration version bound when the lot was first opened.
        # Persisted in every snapshot so out-of-order late re-tests are evaluated
        # against the version active at open-reel time, never the current one.
        self._lot_versions: dict[str, int] = {}
        self._nip_gap_min = float(cfg["nip_gap_min_mm"])
        self._nip_gap_max = float(cfg["nip_gap_max_mm"])
        genesis = self._db.ensure_genesis(self._capture_state(), recipe_tag=self._recipe_tag)
        self._restore_from_state_json(genesis.state_json)

    def _capture_state(self) -> dict[str, object]:
        return {
            "norm": self._norm.export_snapshot().to_dict(),
            "reducer": self._reducer.export_state(),
            "optimizer": self._grad.export_snapshot().to_dict(),
            "drift": self._drift.export_snapshot().to_dict(),
            "lot_versions": dict(sorted(self._lot_versions.items())),
        }

    def _restore_from_state_json(self, state_json: str) -> None:
        state = json.loads(state_json)
        self._norm.restore_snapshot(NormSnapshot.from_dict(state["norm"]))
        # The reducer's exact 10^12 integer sufficient statistics are persisted in the
        # snapshot, so restoring them reconstructs the committed digest bit-for-bit
        # without any re-reduction: identical inputs always reproduce the old result.
        self._reducer.restore_state(state["reducer"])
        self._grad.restore_snapshot(OptimizerSnapshot.from_dict(state["optimizer"]))
        self._drift.restore_snapshot(DriftSnapshot.from_dict(state["drift"]))
        self._lot_versions = {
            str(lot): int(ver) for lot, ver in sorted(dict(state.get("lot_versions", {})).items())
        }

    def _evaluate_legacy_readings(
        self,
        readings: Sequence[CalenderReading],
        cutoff_ts_ms: int | None,
        legacy_version: int,
    ) -> dict[str, object]:
        """Evaluate out-of-order late readings under their open-reel calibration.

        The active pipeline state is never mutated: a throwaway normalizer, reducer,
        and drift fence reproduce the historical version's evaluation in isolation so
        an in-transit old lot's late re-test can never be scored on the new calibration.
        """
        policy = SliceFilterPolicy(
            cutoff_ts_ms=cutoff_ts_ms,
            num_shards=4,
            allowed_recipe_version=legacy_version,
            nip_gap_min_mm=self._nip_gap_min,
            nip_gap_max_mm=self._nip_gap_max,
        )
        sliced = self._slicer.ingest_batch(readings, policy=policy)
        if not sliced.accepted:
            return {
                "recipe_version": legacy_version,
                "accepted_count": 0,
                "rejected_count": len(sliced.rejected),
                "mask_counts": dict(sliced.mask_counts),
                "digest_hash": None,
                "weighted_mean_peel": 0.0,
                "drift_score": 0.0,
                "alert_triggered": False,
            }
        norm = PeelForceNormService(recipe_version=legacy_version, min_std=self._norm.min_std)
        snapshot = norm.fit_slices(sliced.accepted)
        reducer = ToothShardReduceService(recipe_version=legacy_version)
        digest = reducer.reduce_slices(
            norm.transform_slices(sliced.accepted, snapshot=snapshot),
            shard_id="legacy-evaluation",
            recipe_version=legacy_version,
        )
        reducer.register_shard(digest)
        verdict = DelamDriftFenceService(recipe_version=legacy_version).evaluate_digest(digest)
        summary = reducer.summarize_digest(digest)
        return {
            "recipe_version": legacy_version,
            "accepted_count": len(sliced.accepted),
            "rejected_count": len(sliced.rejected),
            "mask_counts": dict(sliced.mask_counts),
            "digest_hash": summary.content_hash,
            "weighted_mean_peel": summary.weighted_mean_peel,
            "drift_score": verdict.drift_score,
            "alert_triggered": verdict.alert_triggered,
            "quarantined_rollers": list(verdict.quarantined_rollers),
        }

    def submit_batch(
        self,
        submission_key: str,
        readings: Sequence[CalenderReading] | Sequence[Mapping[str, object]],
        cutoff_ts_ms: int | None = None,
        shard_id: str | None = None,
        expected_generation: int | None = None,
        commit_optimizer: bool = True,
        recipe_tag: str | None = None,
    ) -> dict[str, object]:
        """Process a micro-batch end-to-end and persist an atomic version snapshot."""
        if not readings:
            raise ValueError("readings must be non-empty")
        parsed: tuple[CalenderReading, ...] = (
            tuple(readings)  # type: ignore[arg-type]
            if isinstance(readings[0], CalenderReading)
            else self._slicer.parse_readings(readings)  # type: ignore[arg-type]
        )
        payload_digest = _readings_payload_digest(parsed, cutoff_ts_ms)
        with self._lock:
            dup = self._db.check_submission(submission_key, payload_digest)
            if dup is not None:
                opt = self._grad.export_snapshot()
                return {
                    "status": dup.status, "submission_key": dup.submission_key,
                    "version_id": dup.version_id, "generation": dup.generation,
                    "shard_id": dup.shard_id, "accepted_count": dup.sample_count,
                    "digest_hash": self._reducer.active_digest.content_hash(),
                    "weights": list(opt.weights), "bias": opt.bias,
                }
            active_snap = self._db.get_active_snapshot()
            if expected_generation is not None and active_snap.generation != expected_generation:
                raise ConcurrencyConflictError(
                    f"Expected generation {expected_generation}, found {active_snap.generation}"
                )

            active_version = self._norm.recipe_version

            # Resolve the calibration version each lot was bound to at open-reel time.
            # New lots are tentatively bound to their stamped version; the registry is
            # only mutated inside the transactional section so a failure rolls it back.
            lot_conflicts: list[dict[str, object]] = []
            resolved_versions: dict[str, int] = dict(self._lot_versions)
            pending_bindings: dict[str, int] = {}
            for reading in parsed:
                bound = resolved_versions.get(reading.belt_lot)
                if bound is None:
                    bound = reading.recipe_version
                    resolved_versions[reading.belt_lot] = bound
                    pending_bindings[reading.belt_lot] = bound
                elif reading.recipe_version != bound:
                    lot_conflicts.append(
                        {
                            "canonical_key": list(reading.canonical_key()),
                            "roller_id": reading.roller_id,
                            "reason": "lot_version_conflict",
                            "bound_version": bound,
                            "submitted_version": reading.recipe_version,
                        }
                    )

            legacy_by_version: dict[int, list[CalenderReading]] = {}
            active_readings: list[CalenderReading] = []
            for reading in parsed:
                bound = resolved_versions[reading.belt_lot]
                if bound == active_version:
                    active_readings.append(reading)
                else:
                    legacy_by_version.setdefault(bound, []).append(reading)

            legacy_evaluations = [
                self._evaluate_legacy_readings(tuple(batch), cutoff_ts_ms, legacy_ver)
                for legacy_ver, batch in sorted(legacy_by_version.items())
            ]

            if not active_readings:
                # Entire submission belongs to in-transit legacy lots: evaluate on the
                # historical calibration without advancing the active ledger version.
                return {
                    "status": "legacy_evaluation",
                    "submission_key": submission_key,
                    "version_id": active_snap.version_id,
                    "generation": active_snap.generation,
                    "accepted_count": sum(item["accepted_count"] for item in legacy_evaluations),
                    "rejected_count": sum(item["rejected_count"] for item in legacy_evaluations),
                    "lot_version_conflicts": lot_conflicts,
                    "legacy_evaluations": legacy_evaluations,
                    "digest_hash": self._reducer.active_digest.content_hash(),
                    "weights": list(self._grad.export_snapshot().weights),
                    "bias": self._grad.export_snapshot().bias,
                }

            backup_json = json.dumps(self._capture_state(), sort_keys=True)
            try:
                # Commit new lot->version bindings inside the transactional boundary.
                self._lot_versions.update(pending_bindings)
                policy = SliceFilterPolicy(
                    cutoff_ts_ms=cutoff_ts_ms,
                    num_shards=4,
                    allowed_recipe_version=active_version,
                    nip_gap_min_mm=self._nip_gap_min,
                    nip_gap_max_mm=self._nip_gap_max,
                )
                sliced = self._slicer.ingest_batch(tuple(active_readings), policy=policy)
                snap = self._norm.fit_slices(sliced.accepted)
                resolved_shard = shard_id or f"sub-{submission_key}"
                digest = self._reducer.reduce_slices(
                    self._norm.transform_slices(sliced.accepted, snapshot=snap),
                    shard_id=resolved_shard,
                    recipe_version=active_version,
                )
                self._shard_slices[resolved_shard] = sliced.accepted
                self._reducer.register_shard(digest)
                self._grad.accumulate_digest(digest)
                step_or_opt = self._grad.commit_step() if commit_optimizer else self._grad.export_snapshot()
                verdict = self._drift.evaluate_digest(self._reducer.active_digest)
                summary = self._reducer.summarize_digest(self._reducer.active_digest)
                receipt = self._db.commit_submission(
                    submission_key, payload_digest, resolved_shard, len(sliced.accepted),
                    self._capture_state(), recipe_tag=recipe_tag, expected_generation=expected_generation,
                )
            except Exception:
                self._restore_from_state_json(backup_json)
                raise
            return {
                "status": receipt.status, "submission_key": receipt.submission_key,
                "version_id": receipt.version_id, "generation": receipt.generation,
                "shard_id": receipt.shard_id, "accepted_count": len(sliced.accepted),
                "rejected_count": len(sliced.rejected), "mask_counts": dict(sliced.mask_counts),
                "lot_version_conflicts": lot_conflicts,
                "legacy_evaluations": legacy_evaluations,
                "digest_hash": summary.content_hash, "weighted_mean_peel": summary.weighted_mean_peel,
                "weights": list(step_or_opt.weights), "bias": step_or_opt.bias,
                "pending_samples": self._grad.pending_samples, "drift_score": verdict.drift_score,
                "alert_triggered": verdict.alert_triggered,
                "quarantined_rollers": list(verdict.quarantined_rollers),
            }

    def retract_shard(
        self, shard_id: str, reason: str = "late_roller_retraction", expected_generation: int | None = None
    ) -> dict[str, object]:
        """Revoke a previously accepted shard and subtract its exact contribution."""
        with self._lock:
            changed = self._db.revoke_shard(shard_id, reason=reason, expected_generation=expected_generation)
            if changed:
                self._reducer.revoke_shard(shard_id)
                old_slices = self._shard_slices.pop(shard_id, None)
                if old_slices:
                    self._norm.retract_slices(old_slices)
            verdict = self._drift.evaluate_digest(self._reducer.active_digest)
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            return {
                "shard_id": shard_id, "revoked": changed, "remaining_count": summary.active_count,
                "digest_hash": summary.content_hash, "drift_score": verdict.drift_score,
            }

    def rollback_version(
        self, target_version_id: int, expected_generation: int | None = None
    ) -> dict[str, object]:
        """Atomically roll back ledger version and restore all downstream stateful modules."""
        with self._lock:
            receipt = self._db.rollback_to_version(target_version_id, expected_generation=expected_generation)
            # Restore normalizer moments, exact reducer statistics, optimizer, drift
            # fence, and lot-version bindings from the target snapshot. The in-memory
            # raw shard cache is cleared; the durable digest comes from the reducer.
            self._restore_from_state_json(receipt.snapshot.state_json)
            self._shard_slices.clear()
            opt = self._grad.export_snapshot()
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            return {
                "previous_version_id": receipt.previous_version_id,
                "active_version_id": receipt.active_version_id,
                "new_generation": receipt.new_generation,
                "state_digest": receipt.snapshot.state_digest,
                "restored_weights": list(opt.weights),
                "restored_bias": opt.bias,
                "pending_samples": self._grad.pending_samples,
                "active_count": summary.active_count,
                "quarantined_rollers": list(self._drift.quarantined_rollers),
            }

    def get_ledger_state(self) -> dict[str, object]:
        """Return synchronized ledger metadata and live module telemetry."""
        with self._lock:
            overview = self._db.get_overview()
            opt = self._grad.export_snapshot()
            summary = self._reducer.summarize_digest(self._reducer.active_digest)
            return {
                "active_version_id": overview.active_version_id,
                "active_generation": overview.active_generation,
                "recipe_tag": overview.recipe_tag,
                "version_count": overview.version_count,
                "audit_count": overview.audit_count,
                "revoked_shards": list(overview.revoked_shards),
                "recent_submissions": list(overview.recent_submissions),
                "active_sample_count": summary.active_count,
                "weighted_mean_peel": summary.weighted_mean_peel,
                "digest_hash": summary.content_hash,
                "weights": list(opt.weights),
                "bias": opt.bias,
                "step_count": opt.step_count,
                "pending_samples": self._grad.pending_samples,
                "quarantined_rollers": list(self._drift.quarantined_rollers),
            }

    def close(self) -> None:
        self._db.close()
