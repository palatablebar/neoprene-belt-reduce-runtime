# Architecture and Design (`neoprene_belt_reduce`)

## 1. Problem Context

Chloroprene synchronous timing belt production applies elastomer skim coats across multi-roller calender stacks (`CAL-LINE-01` .. `CAL-LINE-03`). Inline gauges measure fiberglass cord tension, compound Mooney viscosity, nip gap, roll temperature, and ply peel force along each belt lot. Because telemetry arrives as asynchronous micro-batches from independent roller controllers, naive floating-point aggregation suffers from batch-order drift, catastrophic cancellation on offset baselines, gradient leakage across rollbacks, and unguarded outlier rollers.

## 2. Acyclic Module Dependency Graph

Every domain capability is isolated in its own subpackage exposing `contracts.py` and `service.py`:

```text
calender_roll_slice
   ├──> peel_force_norm
   │       └──> tooth_shard_reduce
   │               ├──> elastomer_grad_step
   │               └──> delam_drift_fence
   └────────────────────────────────────────┐
                                            ▼
belt_snapshot_db ─────────────────> pipeline.py & calender_replay_kit
                                            │
                                            ▼
                                   http_api.py / cli.py
```

Cross-subpackage imports occur strictly along this DAG through public package exports, `contracts.py`, or `service.py`.

## 3. Core Numerical and State Invariants

### 3.1 Causal Gating and Mask Isolation
`calender_roll_slice` evaluates each raw sensor reading before any numerical reduction:
- Readings with `is_padding=True` or `is_splice=True` are isolated into audit rejection counters and contribute zero weight to moments, digests, gradients, or drift scores.
- Any reading with `sample_ts_ms > cutoff_ts_ms` is rejected to prevent future-window leakage into causal shift features.
- Non-finite sensor values or non-positive roller weights are rejected prior to scaling.
- Accepted records are deduplicated on canonical key `(roller_line, belt_lot, gauge_seq)` and sorted deterministically.

### 3.2 Anchor-Subtracted Exact Channel Scaling
`peel_force_norm` represents channel readings as exact `10^12`-scaled Python integers and subtracts the canonical minimum anchor before accumulating first and second integer moments. Re-anchoring during shard merge or retraction uses exact integer shift algebra:
- Merging moments from arbitrary micro-batch splits or shard orderings yields identical mean and standard deviation values.
- Large constant channel offsets (such as `+1e9`) do not suffer loss of variance precision.
- Empty channels and zero-variance channels safely map normalized outputs to `0.0`.

### 3.3 Fixed-Point Exact Shard Reduction and Retraction
`tooth_shard_reduce` quantizes per-sample sufficient statistics (total weight, weighted features, weighted peel target, feature-target cross terms, and weighted Gram entries) to exact `10^12` integer micro-units. Because Python arbitrary-precision integer addition is strictly commutative and associative, single-item, micro-batch, full-batch, shuffled, sharded, and padded modes produce identical `ToothShardDigest` states and SHA-256 content fingerprints. Late roller retractions subtract exact integer deltas without residual drift.

### 3.4 Epoch-Fenced Clamped Gradient Accumulation
`elastomer_grad_step` accumulates exact integer digest terms into pending micro-batch buffers before applying one high-precision regression step in `commit_step()`. Each gradient component is clamped symmetrically to `[-grad_clip_abs, +grad_clip_abs]` before updating the diagonal second-moment preconditioner. Restoring a committed `OptimizerSnapshot` unconditionally clears all uncommitted pending buffers so pre-rollback micro-batches cannot leak into subsequent epochs.

### 3.5 Overflow-Safe Reliability Weighting and Quarantine
`delam_drift_fence` normalizes per-roller reliability scores by subtracting the maximum scaled score prior to exponentiation, preventing overflow on large positive scores and zero-division on large negative scores. Robust cohort deviation relative to the roller median isolates outlier rollers into the quarantine set before computing weighted cohort peel drift.

### 3.6 SQLite WAL Optimistic Concurrency and Rollback
`belt_snapshot_db` persists `calender_versions`, `roll_audit_log`, and `revoked_shards` in WAL mode (`PRAGMA journal_mode=WAL`) using `BEGIN IMMEDIATE` transactions. Every commit and rollback monotonically advances `generation`, fencing stale concurrent writers with `ConcurrencyConflictError`. Reusing a `submission_key` with an identical payload digest returns `duplicate_noop`; reusing it with a modified payload raises `IdempotencyConflictError`.

### 3.7 Calibration Cutover Routing and Rollback Reproducibility
The pipeline keeps a durable `belt_lot -> recipe_version` registry (`lot_versions`) captured in every snapshot. On submission, each reading is resolved against its lot's open-reel binding before any numerical work:
- Readings whose bound version equals the active calibration flow through the normal slice → normalize → reduce → gradient → drift → snapshot path.
- Readings bound to an older in-transit version are routed to `_evaluate_legacy_readings`, a throwaway normalizer/reducer/drift-fence stack at the historical version. It never mutates active state and does not advance the ledger, so a late re-test cannot contaminate the new calibration. A stamp that contradicts the binding is reported (not silently re-bound) as `lot_version_conflicts`.
- Nip-gap bounds (`nip_gap_min_mm`/`nip_gap_max_mm`) are enforced in `SliceFilterPolicy` with reason `nip_gap_out_of_range`, applying identically to active and legacy ingestion.

Rollback reproducibility relies on the reducer's exact integer sufficient statistics persisted inside each snapshot: `restore_state` reconstructs the committed digest bit-for-bit without re-reduction, while the normalizer moments, optimizer (with pending purge), drift quarantine set, and lot registry are restored from the same snapshot. Raw canonical slices remain an in-memory-only cache for exact shard retraction and are cleared on rollback, keeping per-commit snapshot size and time linear in the batch.

### 3.8 Bounded Trial Gate
`trial_gate.CalibrationTrialGate` runs the incumbent and candidate calibrations over the identical raw stream and evaluates a fixed set of deterministic critical gates: nip-gap exclusion, open-reel-version routing of late re-tests, rollback/replay reproducibility, six-mode parity, candidate non-inferiority (peel delta and drift alert), critical-batch outlier fencing, and a `tracemalloc` time/memory budget. The verdict defaults to the safe `hold_incumbent_calibration` (`回落旧版`) whenever any critical gate fails, and only returns `ramp_new_calibration` (`放量新版`) when all critical gates pass; in-transit legacy lots never participate in the ramp decision.

## 4. Phase-2 Extension Hooks

1. **Multi-Recipe Ledger Partitioning**: Extend `calender_versions` indexing with a `compound_family` partition key to manage concurrent recipe lines in one SQLite file.
2. **Pluggable Outlier Detectors**: Inject alternative robust deviation estimators into `DelamDriftFenceService` via a protocol hook without altering `DriftGateDecision`.
3. **Snapshot Retention Pruning**: Add an offline compaction command that archives historical `state_json` rows while keeping genesis and active lineage intact.
