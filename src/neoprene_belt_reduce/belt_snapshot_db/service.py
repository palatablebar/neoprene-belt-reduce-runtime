"""SQLite WAL snapshot ledger service with BEGIN IMMEDIATE transactional fencing."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Mapping

from .contracts import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    LedgerOverview,
    RollbackReceipt,
    ShardRevocationError,
    SnapshotNotFoundError,
    SubmissionReceipt,
    VersionSnapshot,
)


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now_ms() -> int:
    return int(time.time() * 1000)


class BeltSnapshotDbService:
    """Durable SQLite WAL ledger for calender_versions, roll_audit_log, and revoked_shards."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for pragma in (
            "PRAGMA journal_mode=WAL;",
            "PRAGMA synchronous=NORMAL;",
            "PRAGMA busy_timeout=5000;",
            "PRAGMA foreign_keys=ON;",
        ):
            self._conn.execute(pragma)
        self._init_schema()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def _init_schema(self) -> None:
        stmts = (
            "CREATE TABLE IF NOT EXISTS calender_versions ("
            "version_id INTEGER PRIMARY KEY, parent_version INTEGER, generation INTEGER NOT NULL, "
            "recipe_tag TEXT NOT NULL, state_json TEXT NOT NULL, state_digest TEXT NOT NULL, "
            "is_active INTEGER NOT NULL, created_at_ms INTEGER NOT NULL);",
            "CREATE TABLE IF NOT EXISTS roll_audit_log ("
            "submission_key TEXT PRIMARY KEY, version_id INTEGER NOT NULL, payload_digest TEXT NOT NULL, "
            "shard_id TEXT NOT NULL, sample_count INTEGER NOT NULL, status TEXT NOT NULL, "
            "created_at_ms INTEGER NOT NULL);",
            "CREATE TABLE IF NOT EXISTS revoked_shards ("
            "shard_id TEXT PRIMARY KEY, version_id INTEGER NOT NULL, reason TEXT NOT NULL, "
            "revoked_at_ms INTEGER NOT NULL);",
        )
        with self._tx():
            for sql in stmts:
                self._conn.execute(sql)

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> VersionSnapshot:
        return VersionSnapshot(
            int(row["version_id"]),
            None if row["parent_version"] is None else int(row["parent_version"]),
            int(row["generation"]),
            str(row["recipe_tag"]),
            str(row["state_json"]),
            str(row["state_digest"]),
            bool(row["is_active"]),
            int(row["created_at_ms"]),
        )

    def _active_row(self) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM calender_versions WHERE is_active = 1 LIMIT 1;").fetchone()
        if row is None:
            raise SnapshotNotFoundError("No active calender version found")
        return row

    def _verify_gen(self, active: sqlite3.Row, expected_generation: int | None) -> None:
        active_gen = int(active["generation"])
        if expected_generation is not None and active_gen != expected_generation:
            raise ConcurrencyConflictError(f"Expected generation {expected_generation}, found {active_gen}")

    def ensure_genesis(
        self, initial_state: Mapping[str, object], recipe_tag: str = "CR-TOOTH-STD-V1"
    ) -> VersionSnapshot:
        """Ensure version 1 exists as the genesis snapshot if the ledger is empty."""
        with self._tx():
            row = self._conn.execute("SELECT * FROM calender_versions WHERE is_active = 1 LIMIT 1;").fetchone()
            if row is not None:
                return self._row_to_snapshot(row)
            state_json = _canonical_json(initial_state)
            self._conn.execute(
                "INSERT INTO calender_versions VALUES (1, NULL, 1, ?, ?, ?, 1, ?);",
                (recipe_tag, state_json, _sha256_hex(state_json), _now_ms()),
            )
            return self._row_to_snapshot(self._active_row())

    def get_active_snapshot(self) -> VersionSnapshot:
        with self._lock:
            return self._row_to_snapshot(self._active_row())

    def get_version(self, version_id: int) -> VersionSnapshot:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM calender_versions WHERE version_id = ?;", (version_id,)
            ).fetchone()
            if row is None:
                raise SnapshotNotFoundError(f"Version {version_id} not found")
            return self._row_to_snapshot(row)

    def check_submission(self, submission_key: str, payload_digest: str) -> SubmissionReceipt | None:
        """Inspect idempotency log before mutating in-memory pipeline state."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM roll_audit_log WHERE submission_key = ?;", (submission_key,)
            ).fetchone()
            if row is None:
                return None
            existing_digest = str(row["payload_digest"])
            if existing_digest != payload_digest:
                raise IdempotencyConflictError(f"Submission key '{submission_key}' digest mismatch")
            return SubmissionReceipt(
                submission_key, int(row["version_id"]), self.get_active_snapshot().generation,
                str(row["shard_id"]), existing_digest, int(row["sample_count"]), "duplicate_noop",
            )

    def commit_submission(
        self,
        submission_key: str,
        payload_digest: str,
        shard_id: str,
        sample_count: int,
        new_state: Mapping[str, object],
        recipe_tag: str | None = None,
        expected_generation: int | None = None,
    ) -> SubmissionReceipt:
        """Atomically persist a new version snapshot and audit log entry."""
        if not submission_key:
            raise ValueError("submission_key must be non-empty")
        with self._tx():
            existing = self._conn.execute(
                "SELECT * FROM roll_audit_log WHERE submission_key = ?;", (submission_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise IdempotencyConflictError(f"Submission key '{submission_key}' reused with different payload")
                return SubmissionReceipt(
                    submission_key, int(existing["version_id"]), int(self._active_row()["generation"]),
                    str(existing["shard_id"]), str(existing["payload_digest"]), int(existing["sample_count"]),
                    "duplicate_noop",
                )
            active = self._active_row()
            self._verify_gen(active, expected_generation)
            max_row = self._conn.execute(
                "SELECT MAX(version_id) AS mv, MAX(generation) AS mg FROM calender_versions;"
            ).fetchone()
            next_vid, next_gen = int(max_row["mv"]) + 1, int(max_row["mg"]) + 1
            tag = str(active["recipe_tag"]) if recipe_tag is None else recipe_tag
            state_json, now = _canonical_json(new_state), _now_ms()
            self._conn.execute("UPDATE calender_versions SET is_active = 0;")
            self._conn.execute(
                "INSERT INTO calender_versions VALUES (?, ?, ?, ?, ?, ?, 1, ?);",
                (next_vid, int(active["version_id"]), next_gen, tag, state_json, _sha256_hex(state_json), now),
            )
            self._conn.execute(
                "INSERT INTO roll_audit_log VALUES (?, ?, ?, ?, ?, 'committed', ?);",
                (submission_key, next_vid, payload_digest, shard_id, sample_count, now),
            )
            return SubmissionReceipt(
                submission_key, next_vid, next_gen, shard_id, payload_digest, sample_count, "committed"
            )

    def revoke_shard(
        self, shard_id: str, reason: str = "late_roller_retraction", expected_generation: int | None = None
    ) -> bool:
        """Record a late shard revocation in revoked_shards and update audit status."""
        with self._tx():
            self._verify_gen(self._active_row(), expected_generation)
            if self._conn.execute("SELECT 1 FROM revoked_shards WHERE shard_id = ?;", (shard_id,)).fetchone():
                return False
            found = self._conn.execute(
                "SELECT version_id FROM roll_audit_log WHERE shard_id = ? LIMIT 1;", (shard_id,)
            ).fetchone()
            if found is None:
                raise ShardRevocationError(f"Unknown shard_id: {shard_id}")
            self._conn.execute(
                "INSERT INTO revoked_shards VALUES (?, ?, ?, ?);",
                (shard_id, int(found["version_id"]), reason, _now_ms()),
            )
            self._conn.execute("UPDATE roll_audit_log SET status = 'revoked' WHERE shard_id = ?;", (shard_id,))
            return True

    def rollback_to_version(
        self, target_version_id: int, expected_generation: int | None = None
    ) -> RollbackReceipt:
        """Atomically activate a prior snapshot and bump monotonic generation fence."""
        with self._tx():
            active = self._active_row()
            self._verify_gen(active, expected_generation)
            target = self._conn.execute(
                "SELECT * FROM calender_versions WHERE version_id = ?;", (target_version_id,)
            ).fetchone()
            if target is None:
                raise SnapshotNotFoundError(f"Target version {target_version_id} not found")
            next_gen = int(self._conn.execute("SELECT MAX(generation) FROM calender_versions;").fetchone()[0]) + 1
            self._conn.execute("UPDATE calender_versions SET is_active = 0;")
            self._conn.execute(
                "UPDATE calender_versions SET is_active = 1, generation = ? WHERE version_id = ?;",
                (next_gen, target_version_id),
            )
            refreshed = self._conn.execute(
                "SELECT * FROM calender_versions WHERE version_id = ?;", (target_version_id,)
            ).fetchone()
            assert refreshed is not None
            return RollbackReceipt(
                int(active["version_id"]), target_version_id, next_gen, self._row_to_snapshot(refreshed)
            )

    def get_overview(self, recent_limit: int = 10) -> LedgerOverview:
        """Return operational summary of versions, submissions, and revocations."""
        with self._lock:
            active = self.get_active_snapshot()
            v_cnt = int(self._conn.execute("SELECT COUNT(*) FROM calender_versions;").fetchone()[0])
            a_cnt = int(self._conn.execute("SELECT COUNT(*) FROM roll_audit_log;").fetchone()[0])
            rev_rows = self._conn.execute("SELECT shard_id FROM revoked_shards ORDER BY shard_id ASC;").fetchall()
            sub_rows = self._conn.execute(
                "SELECT submission_key, version_id, shard_id, sample_count, status, created_at_ms "
                "FROM roll_audit_log ORDER BY created_at_ms DESC, submission_key DESC LIMIT ?;",
                (recent_limit,),
            ).fetchall()
            return LedgerOverview(
                active.version_id, active.generation, active.recipe_tag, v_cnt, a_cnt,
                tuple(str(r["shard_id"]) for r in rev_rows),
                tuple(dict(r) for r in sub_rows),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
