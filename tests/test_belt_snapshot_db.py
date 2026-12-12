"""Unit tests for belt_snapshot_db SQLite WAL ledger, idempotency, and rollback."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from neoprene_belt_reduce.belt_snapshot_db import (
    BeltSnapshotDbService,
    ConcurrencyConflictError,
    IdempotencyConflictError,
    ShardRevocationError,
    SnapshotNotFoundError,
)


class TestBeltSnapshotDb(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "calender_wal.db")
            svc = BeltSnapshotDbService(db_file)
            try:
                svc.ensure_genesis({"weights": [0.0, 0.0, 0.0, 0.0]})
                conn = sqlite3.connect(db_file)
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                svc.close()

    def test_idempotent_submission_replay_and_digest_conflict(self) -> None:
        svc = BeltSnapshotDbService(":memory:")
        try:
            g = svc.ensure_genesis({"step": 0})
            r1 = svc.commit_submission(
                "batch-001", "digest-aaa", "shard-01", 10, {"step": 1}, expected_generation=g.generation
            )
            self.assertEqual(r1.status, "committed")
            self.assertEqual(r1.version_id, 2)

            r2 = svc.commit_submission("batch-001", "digest-aaa", "shard-01", 10, {"step": 1})
            self.assertEqual(r2.status, "duplicate_noop")
            self.assertEqual(r2.version_id, 2)

            with self.assertRaises(IdempotencyConflictError):
                svc.commit_submission("batch-001", "digest-bbb", "shard-01", 10, {"step": 9})
        finally:
            svc.close()

    def test_optimistic_generation_concurrency_conflict(self) -> None:
        svc = BeltSnapshotDbService(":memory:")
        try:
            g = svc.ensure_genesis({"step": 0})
            svc.commit_submission(
                "batch-a", "dig-a", "shard-a", 4, {"step": 1}, expected_generation=g.generation
            )
            with self.assertRaises(ConcurrencyConflictError):
                svc.commit_submission(
                    "batch-b", "dig-b", "shard-b", 4, {"step": 2}, expected_generation=g.generation
                )
        finally:
            svc.close()

    def test_late_shard_revocation_and_unknown_shard_error(self) -> None:
        svc = BeltSnapshotDbService(":memory:")
        try:
            svc.ensure_genesis({"step": 0})
            svc.commit_submission("batch-r", "dig-r", "shard-rev-1", 6, {"step": 1})
            first = svc.revoke_shard("shard-rev-1", reason="delam_lab_reject")
            second = svc.revoke_shard("shard-rev-1", reason="delam_lab_reject")
            self.assertTrue(first)
            self.assertFalse(second)
            overview = svc.get_overview()
            self.assertIn("shard-rev-1", overview.revoked_shards)
            with self.assertRaises(ShardRevocationError):
                svc.revoke_shard("nonexistent-shard")
        finally:
            svc.close()

    def test_atomic_rollback_bumps_generation_and_fences_stale_writers(self) -> None:
        svc = BeltSnapshotDbService(":memory:")
        try:
            g = svc.ensure_genesis({"step": 0})
            r1 = svc.commit_submission("k1", "d1", "s1", 5, {"step": 1}, expected_generation=g.generation)
            r2 = svc.commit_submission("k2", "d2", "s2", 5, {"step": 2}, expected_generation=r1.generation)

            rb = svc.rollback_to_version(1, expected_generation=r2.generation)
            self.assertEqual(rb.previous_version_id, 3)
            self.assertEqual(rb.active_version_id, 1)
            self.assertGreater(rb.new_generation, r2.generation)
            self.assertEqual(svc.get_active_snapshot().version_id, 1)

            with self.assertRaises(ConcurrencyConflictError):
                svc.commit_submission("k3", "d3", "s3", 5, {"step": 3}, expected_generation=r2.generation)
        finally:
            svc.close()

    def test_missing_version_raises_snapshot_not_found(self) -> None:
        svc = BeltSnapshotDbService(":memory:")
        try:
            svc.ensure_genesis({"step": 0})
            with self.assertRaises(SnapshotNotFoundError):
                svc.get_version(999)
            with self.assertRaises(SnapshotNotFoundError):
                svc.rollback_to_version(999)
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
