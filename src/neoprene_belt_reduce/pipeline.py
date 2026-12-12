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
        self._shard_slices: dict[str, tuple[CanonicalSlice, ...]] = {}
        genesis = self._db.ensure_genesis(self._capture_state(), recipe_tag=self._recipe_tag)
        self._restore_from_state_json(genesis.state_json)

    def _capture_state(self) -> dict[str, object]:
        return {
            "norm": self._norm.export_snapshot().to_dict(),
            "reducer": self._reducer.export_state(),
            "optimizer": self._grad.export_snapshot().to_dict(),
            "drift": self._drift.export_snapshot().to_dict(),
        }

    def _restore_from_state_json(self, state_json: str) -> None:
        state = json.loads(state_json)
        self._norm.restore_snapshot(NormSnapshot.from_dict(state["norm"]))
        self._reducer.restore_state(state["reducer"])
        self._grad.restore_snapshot(OptimizerSnapshot.from_dict(state["optimizer"]))
        self._drift.restore_snapshot(DriftSnapshot.from_dict(state["drift"]))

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
            backup_json = json.dumps(self._capture_state(), sort_keys=True)
            try:
                policy = SliceFilterPolicy(
                    cutoff_ts_ms=cutoff_ts_ms, num_shards=4, allowed_recipe_version=self._norm.recipe_version
                )
                sliced = self._slicer.ingest_batch(parsed, policy=policy)
                snap = self._norm.fit_slices(sliced.accepted)
                resolved_shard = shard_id or f"sub-{submission_key}"
                digest = self._reducer.reduce_slices(
                    self._norm.transform_slices(sliced.accepted, snapshot=snap),
                    shard_id=resolved_shard,
                    recipe_version=self._norm.recipe_version,
                )
                self._reducer.register_shard(digest)
                self._shard_slices[resolved_shard] = sliced.accepted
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
