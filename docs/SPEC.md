# Engineering Specification (`neoprene_belt_reduce`)

## 1. Runtime and Packaging Constraints

- **Runtime**: Python 3.11+ standard library only (`dependencies = []` in `pyproject.toml`).
- **Persistence**: Embedded SQLite 3 in WAL journal mode (`calender_versions`, `roll_audit_log`, `revoked_shards`).
- **Concurrency**: Process-local `RLock` synchronization combined with SQLite `BEGIN IMMEDIATE` and monotonic optimistic `generation` tokens.
- **Deterministic Numerics**: `10^12` fixed-point scaled integers for reduction and anchor-shifted channel moments; `Decimal` 50-digit arithmetic with `ROUND_HALF_EVEN` quantization for final outputs.

## 2. Data Contracts

### 2.1 Sensor Channels
Each `CalenderReading` carries four feature channels and one peel target:
- `cord_tension_n` (N)
- `compound_mooney` (ML 1+4 @ 100 C)
- `nip_gap_mm` (mm)
- `roll_temp_c` (C)
- `peel_force_n_mm` (N/mm)

Auxiliary metadata fields:
- Canonical identity: `(roller_line, belt_lot, gauge_seq)`
- Station & time: `roller_id`, `sample_ts_ms`
- Masking & weights: `roller_weight`, `is_splice`, `is_padding`, `recipe_version`

### 2.2 Snapshot Ledger Schema
- `calender_versions(version_id, parent_version, generation, recipe_tag, state_json, state_digest, is_active, created_at_ms)`
- `roll_audit_log(submission_key, version_id, payload_digest, shard_id, sample_count, status, created_at_ms)`
- `revoked_shards(shard_id, version_id, reason, revoked_at_ms)`

## 3. HTTP API Contract

| Method | Path | Success | Error Mapping |
| --- | --- | --- | --- |
| `GET` | `/healthz` | `200 OK` | - |
| `GET` | `/routes` | `200 OK` | - |
| `POST` | `/api/v1/calender/submit` | `200 OK` (`committed` / `duplicate_noop`) | `400` invalid payload, `409` idempotency or generation conflict |
| `GET` | `/api/v1/calender/ledger` | `200 OK` | - |
| `POST` | `/api/v1/calender/rollback` | `200 OK` | `400` missing target, `404` unknown version, `409` stale generation |
| `POST` | `/api/v1/calender/replay` | `200 OK` | `400` unsupported replay mode |

## 4. CLI Contract

- `python3 -m neoprene_belt_reduce demo [--items N] [--seed S] [--db PATH]`
- `python3 -m neoprene_belt_reduce bench [--items N] [--batches B] [--seed S]`
- `python3 -m neoprene_belt_reduce fault-replay [--seed S]`
- `python3 -m neoprene_belt_reduce trial-gate [--seed S] [--incumbent V1] [--candidate V2]`
- `python3 -m neoprene_belt_reduce serve [--host H] [--port P] [--db PATH]`

All non-serving subcommands emit deterministic JSON to `stdout` and return exit code `0` on pass (`1` if `fault-replay` detects any invariant failure).

## 5. Verification Criteria

1. Six-mode parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`) yields identical `digest_hash`, regression `(weights, bias)`, `drift_score`, and channel moments.
2. Rolling back to a prior version restores normalizer moments, shard reducer digests, optimizer weights, and drift quarantine sets atomically while setting `pending_samples = 0` and advancing `generation`.
3. Streaming micro-batch benchmark reports positive throughput (`items_per_sec`), finite `p95_latency_ms`, and bounded `peak_memory_kib` under `tracemalloc`.
4. Phase-2 enhancements (multi-recipe partitioning, pluggable drift scoring, snapshot archival) remain cleanly decoupled behind existing snapshot JSON contracts.
5. Calibration cutover safety:
   - A belt lot retains the `recipe_version` bound at open-reel time; late out-of-order re-tests return status `legacy_evaluation` evaluated under that version without advancing the active ledger, and contradictory stamps surface as `lot_version_conflicts`.
   - Readings outside `nip_gap_min_mm`/`nip_gap_max_mm` are rejected as `nip_gap_out_of_range` on both active and legacy evaluation paths and never enter peel-strength reduction.
   - After rollback the restored digest, weighted mean peel, and regression weights equal the values committed at the target version, and a clean replay of the identical inputs reproduces the old-version digest bit-for-bit.
6. The `trial-gate` verdict is `ramp_new_calibration` only when every critical gate passes (nip-gap exclusion, open-reel-version routing, rollback reproducibility, six-mode parity, candidate non-inferiority, critical-batch outlier fencing, resource budget); any critical failure forces `hold_incumbent_calibration` on the incumbent version.
