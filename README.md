> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Neoprene Belt Reduce (`neoprene_belt_reduce`)

A pure Python 3.11 standard-library engine for chloroprene (CR) timing belt calendering rubber-coating peel-strength feature reduction, micro-batch gradient updates, delamination drift gating, and SQLite WAL versioned rollback.

## Local Verification and CLI Quick Start

Run the full unit test suite directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed locally, the same suite runs via `pyproject.toml`:

```bash
pytest -q
```

Run the built-in CLI workflows:

```bash
# End-to-end calendering batch submission, idempotent replay, and atomic rollback
PYTHONPATH=src python3 -m neoprene_belt_reduce demo --items 24 --seed 42

# Streaming micro-batch throughput, P95 latency, and tracemalloc peak memory check
PYTHONPATH=src python3 -m neoprene_belt_reduce bench --items 400 --batches 20 --seed 42

# Six-mode parity audit, late shard retraction, rollback pending purge, and roller quarantine
PYTHONPATH=src python3 -m neoprene_belt_reduce fault-replay --seed 42

# Bounded V1-vs-V2 calibration trial gate with the ramp/hold rollout verdict
PYTHONPATH=src python3 -m neoprene_belt_reduce trial-gate --seed 42

# Launch local HTTP API server
PYTHONPATH=src python3 -m neoprene_belt_reduce serve --host 127.0.0.1 --port 8000
```

## Domain Architecture and Module Boundaries

During multi-roller calendering of chloroprene synchronous timing belts, ply peel strength (`peel_force_n_mm`) depends on fiberglass cord tension (`cord_tension_n`), compound Mooney viscosity (`compound_mooney`), calender nip gap (`nip_gap_mm`), and roll surface temperature (`roll_temp_c`). Distributed line controllers emit micro-batches of varying sizes and arrival orders, alongside splice transitions, padded buffer slots, and late lab retractions.

The codebase is partitioned into seven isolated subpackages wired in an acyclic dependency graph:

| Subpackage | Responsibility |
| --- | --- |
| `calender_roll_slice` | Multi-roller sensor intake, causal timestamp cutoff, splice/padding mask isolation, finite value validation, and deterministic `(roller_line, belt_lot, gauge_seq)` shard bucketing. |
| `peel_force_norm` | Two-pass anchor-subtracted integer moment scaling across channels with zero-variance and empty-channel protection, associative parallel merge, and exact slice retraction. |
| `tooth_shard_reduce` | Fixed-point `10^12` scaled-integer shard summation guaranteeing commutative and associative equivalence across single, micro-batch, full-batch, shuffled, sharded, and padded execution, plus exact late-roller retraction deltas. |
| `elastomer_grad_step` | Per-feature clamped diagonal-preconditioned micro-batch gradient accumulator for peel-strength regression weights with epoch fencing and full pending-buffer purge upon snapshot restore. |
| `delam_drift_fence` | Cross-batch delamination drift tracker, max-shifted overflow/underflow-safe roller reliability weighting, robust outlier-roller quarantine, and recipe-version fencing. |
| `belt_snapshot_db` | SQLite WAL snapshot database (`calender_versions`, `roll_audit_log`, `revoked_shards`) using `BEGIN IMMEDIATE` optimistic generation fencing, idempotent submission replay, late revocation, and atomic version rollback. |
| `calender_replay_kit` | Six-mode parity audit engine, fault-injection replay suite, and `tracemalloc` bounded-memory streaming benchmark runner. |
| `trial_gate` | Bounded V1-vs-V2 calibration trial engine that re-exercises the cutover invariants and emits an evidence-based ramp (`放量新版`) or hold (`回落旧版`) verdict with per-gate evidence and resource-budget telemetry. |

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`. See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for detailed state contracts and operational invariants.

## Calibration Cutover Invariants

When a new calibration (e.g. `recipe_version=2`) is trialed while older belt lots are still in transit, the pipeline enforces three field-facing guarantees:

1. **Open-reel version binding.** Each `belt_lot` is bound to the calibration version active when it was first opened (persisted in every snapshot as `lot_versions`). An out-of-order, late re-test of an in-transit lot is evaluated under that bound version via an isolated read-only `legacy_evaluation` (status `legacy_evaluation`, ledger version not advanced), never silently scored on the new calibration. A reading whose `recipe_version` contradicts the lot binding is reported under `lot_version_conflicts`.
2. **Out-of-range nip-gap exclusion.** Readings whose `nip_gap_mm` falls outside `nip_gap_min_mm` / `nip_gap_max_mm` (config defaults `0.5`–`3.0` mm) are rejected with reason `nip_gap_out_of_range` and contribute zero weight to moments, digests, gradients, drift, or peel strength — on both the active and legacy paths.
3. **Rollback reproducibility.** The reducer's exact `10^12` integer sufficient statistics are persisted in each snapshot, so rolling back restores the committed digest, peel strength, and weights bit-for-bit; the same inputs replayed from a clean start reproduce the old-version result, and uncommitted pending gradients are purged.

## HTTP API Endpoints

The standard-library `ThreadingHTTPServer` exposes a handler-registry JSON API:

- `GET /healthz`: Liveness probe reporting active `version_id` and `generation`.
- `GET /routes`: Declarative route listing with HTTP method, path, and description.
- `POST /api/v1/calender/submit`: Validate, normalize, reduce, update weights, evaluate drift, and persist an atomic version snapshot. Supports `submission_key`, `readings`, `cutoff_ts_ms`, `shard_id`, `expected_generation`, and `commit_optimizer`.
- `GET /api/v1/calender/ledger`: Inspect active ledger version, monotonic generation, revoked shards, recent submissions, weights, and quarantined rollers.
- `POST /api/v1/calender/rollback`: Atomically restore a target `target_version_id` across the WAL ledger and all stateful downstream modules while purging uncommitted pending gradients.
- `POST /api/v1/calender/replay`: Run on-demand `parity` (six-mode equivalence) or `fault` (idempotency, retraction, rollback, quarantine) verification suites.

## Configuration and Phase-2 Roadmap

Runtime defaults are loaded from `config/defaults.json` (`fixed_point_scale`, channel thresholds, gradient clipping limits, drift quarantine bounds, and HTTP bind defaults).

Planned Phase-2 extensions (intentionally scoped out of the initial pure-stdlib release):

1. **Multi-Compound Recipe Branching**: Parallel version trees for simultaneous CR and HNBR belt lines sharing one ledger database.
2. **Async Roller Telemetry Transport**: Streaming binary frame ingestion over persistent TCP channels with backpressure watermarks.
3. **Cold Snapshot Compaction**: Periodic archival of superseded `calender_versions` payloads beyond a configurable retention window.

## Optional Container Deployment

To build and launch the HTTP API service in an isolated Python 3.11 container mapped to host port `18572`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18572/healthz
docker compose down
```
