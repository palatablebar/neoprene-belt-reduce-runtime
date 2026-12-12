"""Command-line interface for demo, streaming bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from neoprene_belt_reduce.calender_replay_kit import (
    CalenderReplayKitService,
    generate_calender_dataset,
)
from neoprene_belt_reduce.http_api import CalenderHttpRouter, create_http_server
from neoprene_belt_reduce.pipeline import CalenderPipeline
from neoprene_belt_reduce.trial_gate import CalibrationTrialGate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neoprene_belt_reduce",
        description="Chloroprene timing belt calendering peel-strength micro-batch reduction engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end calendering batch, replay, and rollback demo")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed")
    p_demo.add_argument("--items", type=int, default=24, help="Number of calender slices")
    p_demo.add_argument("--db", type=str, default=":memory:", help="SQLite ledger path")

    p_bench = sub.add_parser("bench", help="Benchmark streaming throughput, P95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=400, help="Total readings to process")
    p_bench.add_argument("--batches", type=int, default=20, help="Number of streaming micro-batches")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed")

    p_fault = sub.add_parser("fault-replay", help="Verify six-mode parity, rollback purge, and quarantine")
    p_fault.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed")

    p_trial = sub.add_parser(
        "trial-gate",
        help="Bounded V1-vs-V2 calibration trial returning a ramp/hold verdict with evidence",
    )
    p_trial.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed")
    p_trial.add_argument("--incumbent", type=int, default=1, help="Incumbent calibration version")
    p_trial.add_argument("--candidate", type=int, default=2, help="Candidate calibration version")

    p_serve = sub.add_parser("serve", help="Run the stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    p_serve.add_argument(
        "--db",
        type=str,
        default=os.environ.get("NEOPRENE_BELT_DB", ":memory:"),
        help="SQLite WAL ledger file path",
    )
    return parser


def run_demo(seed: int = 42, items: int = 24, db_path: str = ":memory:") -> dict[str, object]:
    """Execute a complete submission, idempotent replay, and rollback demonstration."""
    pipeline = CalenderPipeline(db_path=db_path)
    try:
        dataset = generate_calender_dataset(num_items=items, seed=seed)
        mid = max(1, len(dataset) // 2)
        first = pipeline.submit_batch(
            submission_key="demo-shift-a",
            readings=dataset[:mid],
            shard_id="shift-a",
        )
        replay_dup = pipeline.submit_batch(
            submission_key="demo-shift-a",
            readings=dataset[:mid],
            shard_id="shift-a",
        )
        second = pipeline.submit_batch(
            submission_key="demo-shift-b",
            readings=dataset[mid:],
            shard_id="shift-b",
            expected_generation=int(first["generation"]),
        )
        rollback = pipeline.rollback_version(
            target_version_id=int(first["version_id"]),
            expected_generation=int(second["generation"]),
        )
        ledger = pipeline.get_ledger_state()
        return {
            "command": "demo",
            "first_submission": {
                "version_id": first["version_id"],
                "generation": first["generation"],
                "accepted_count": first["accepted_count"],
                "weighted_mean_peel": first["weighted_mean_peel"],
            },
            "idempotent_replay_status": replay_dup["status"],
            "second_submission_version": second["version_id"],
            "rollback_result": rollback,
            "final_ledger": {
                "active_version_id": ledger["active_version_id"],
                "active_generation": ledger["active_generation"],
                "active_sample_count": ledger["active_sample_count"],
                "pending_samples": ledger["pending_samples"],
            },
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 20, seed: int = 42) -> dict[str, object]:
    """Execute bounded-memory streaming benchmark and return structured JSON telemetry."""
    kit = CalenderReplayKitService()
    report = kit.run_benchmark(items=items, batches=batches, seed=seed)
    payload = report.to_dict()
    payload["command"] = "bench"
    return payload


def run_fault_replay(seed: int = 42) -> dict[str, object]:
    """Execute six-mode parity and fault-injection replay suite."""
    kit = CalenderReplayKitService()
    report = kit.run_fault_replay(seed=seed)
    payload = report.to_dict()
    payload["command"] = "fault-replay"
    return payload


def run_trial_gate(seed: int = 42, incumbent: int = 1, candidate: int = 2) -> dict[str, object]:
    """Run the bounded calibration trial and return the ramp/hold verdict with evidence."""
    gate = CalibrationTrialGate(
        incumbent_version=incumbent, candidate_version=candidate, seed=seed
    )
    payload = gate.run().to_dict()
    payload["command"] = "trial-gate"
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        output = run_demo(seed=args.seed, items=args.items, db_path=args.db)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        output = run_bench(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        output = run_fault_replay(seed=args.seed)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if bool(output["all_passed"]) else 1

    if args.command == "trial-gate":
        output = run_trial_gate(
            seed=args.seed, incumbent=args.incumbent, candidate=args.candidate
        )
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "serve":
        pipeline = CalenderPipeline(db_path=args.db)
        router = CalenderHttpRouter(pipeline=pipeline)
        server = create_http_server(args.host, args.port, router)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "db": args.db,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2
