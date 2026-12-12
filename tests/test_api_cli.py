"""Unit tests for HTTP handler-registry dispatch, ephemeral HTTP smoke test, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import Request, urlopen

from neoprene_belt_reduce.calender_replay_kit import generate_calender_dataset
from neoprene_belt_reduce.cli import main as cli_main
from neoprene_belt_reduce.http_api import CalenderHttpRouter, create_http_server
from neoprene_belt_reduce.pipeline import CalenderPipeline


def _readings_as_dicts(count: int = 8, seed: int = 42) -> list[dict[str, object]]:
    items = generate_calender_dataset(num_items=count, seed=seed)
    return [
        {
            "roller_line": r.roller_line,
            "belt_lot": r.belt_lot,
            "gauge_seq": r.gauge_seq,
            "roller_id": r.roller_id,
            "sample_ts_ms": r.sample_ts_ms,
            "cord_tension_n": r.cord_tension_n,
            "compound_mooney": r.compound_mooney,
            "nip_gap_mm": r.nip_gap_mm,
            "roll_temp_c": r.roll_temp_c,
            "peel_force_n_mm": r.peel_force_n_mm,
            "roller_weight": r.roller_weight,
            "is_splice": r.is_splice,
            "is_padding": r.is_padding,
            "recipe_version": r.recipe_version,
        }
        for r in items
    ]


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CalenderPipeline(db_path=":memory:")
        self.router = CalenderHttpRouter(pipeline=self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        r_status, routes_body = self.router.dispatch("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {item["path"] for item in routes_body["routes"]}  # type: ignore[index]
        self.assertIn("/api/v1/calender/submit", paths)
        self.assertIn("/api/v1/calender/ledger", paths)
        self.assertIn("/api/v1/calender/rollback", paths)
        self.assertIn("/api/v1/calender/replay", paths)

    def test_submit_idempotent_and_conflict_status_codes(self) -> None:
        rows = _readings_as_dicts(6, seed=10)
        body = json.dumps({"submission_key": "http-k1", "readings": rows}).encode("utf-8")
        st1, res1 = self.router.dispatch("POST", "/api/v1/calender/submit", body)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["status"], "committed")

        st2, res2 = self.router.dispatch("POST", "/api/v1/calender/submit", body)
        self.assertEqual(st2, 200)
        self.assertEqual(res2["status"], "duplicate_noop")

        altered = json.dumps(
            {"submission_key": "http-k1", "readings": _readings_as_dicts(6, seed=99)}
        ).encode("utf-8")
        st3, _ = self.router.dispatch("POST", "/api/v1/calender/submit", altered)
        self.assertEqual(st3, 409)

    def test_ledger_and_rollback_purges_pending_samples(self) -> None:
        rows_a = _readings_as_dicts(6, seed=1)
        rows_b = _readings_as_dicts(6, seed=2)
        st1, r1 = self.router.dispatch(
            "POST",
            "/api/v1/calender/submit",
            json.dumps({"submission_key": "sub-1", "readings": rows_a}).encode("utf-8"),
        )
        self.assertEqual(st1, 200)

        st2, r2 = self.router.dispatch(
            "POST",
            "/api/v1/calender/submit",
            json.dumps(
                {
                    "submission_key": "sub-2",
                    "readings": rows_b,
                    "commit_optimizer": False,
                    "expected_generation": r1["generation"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(st2, 200)
        self.assertEqual(r2["pending_samples"], 6)

        rb_st, rb = self.router.dispatch(
            "POST",
            "/api/v1/calender/rollback",
            json.dumps(
                {
                    "target_version_id": r1["version_id"],
                    "expected_generation": r2["generation"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(rb_st, 200)
        self.assertEqual(rb["pending_samples"], 0)

        led_st, ledger = self.router.dispatch("GET", "/api/v1/calender/ledger")
        self.assertEqual(led_st, 200)
        self.assertEqual(ledger["active_version_id"], r1["version_id"])

    def test_replay_endpoint_parity_and_fault_modes(self) -> None:
        st_p, parity = self.router.dispatch(
            "POST",
            "/api/v1/calender/replay",
            json.dumps({"mode": "parity", "seed": 42}).encode("utf-8"),
        )
        self.assertEqual(st_p, 200)
        self.assertTrue(parity["all_equal"])

        st_f, fault = self.router.dispatch(
            "POST",
            "/api/v1/calender/replay",
            json.dumps({"mode": "fault", "seed": 42}).encode("utf-8"),
        )
        self.assertEqual(st_f, 200)
        self.assertTrue(fault["all_passed"])

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.router)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/calender/replay",
                data=json.dumps({"mode": "parity", "seed": 7}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["all_equal"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv, check_key in [
            (["demo", "--items", "12", "--seed", "42"], "rollback_result"),
            (["bench", "--items", "60", "--batches", "6", "--seed", "42"], "peak_memory_kib"),
            (["fault-replay", "--seed", "42"], "all_passed"),
        ]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIn(check_key, parsed)


if __name__ == "__main__":
    unittest.main()
