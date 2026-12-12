"""Contracts for SQLite WAL calender version snapshots and submission auditing."""

from __future__ import annotations

from dataclasses import dataclass


class ConcurrencyConflictError(RuntimeError):
    """Raised when optimistic generation check detects a concurrent write or rollback."""


class IdempotencyConflictError(ValueError):
    """Raised when a reused submission key carries a different payload digest."""


class SnapshotNotFoundError(KeyError):
    """Raised when a requested calender version snapshot does not exist."""


class ShardRevocationError(ValueError):
    """Raised when revoking an unknown shard identifier."""


@dataclass(frozen=True)
class VersionSnapshot:
    """Persisted point-in-time state snapshot for a calender recipe version."""

    version_id: int
    parent_version: int | None
    generation: int
    recipe_tag: str
    state_json: str
    state_digest: str
    is_active: bool
    created_at_ms: int


@dataclass(frozen=True)
class SubmissionReceipt:
    """Outcome of recording a micro-batch submission in the WAL ledger."""

    submission_key: str
    version_id: int
    generation: int
    shard_id: str
    payload_digest: str
    sample_count: int
    status: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Atomic version rollback result with monotonically fenced generation."""

    previous_version_id: int
    active_version_id: int
    new_generation: int
    snapshot: VersionSnapshot


@dataclass(frozen=True)
class LedgerOverview:
    """Operational summary of the calender snapshot database."""

    active_version_id: int
    active_generation: int
    recipe_tag: str
    version_count: int
    audit_count: int
    revoked_shards: tuple[str, ...]
    recent_submissions: tuple[dict[str, object], ...]
