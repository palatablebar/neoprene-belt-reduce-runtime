"""Module execution entry point for `python3 -m neoprene_belt_reduce`."""

from __future__ import annotations

import json
import sys
from typing import Sequence

from .cli import main


def _emit_error(code: str, message: str) -> None:
    payload = {"error": code, "message": message}
    print(json.dumps(payload, sort_keys=True), file=sys.stderr)


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI and emit structured JSON diagnostics on uncaught value errors."""
    try:
        return main(argv)
    except ValueError as exc:
        _emit_error("invalid_argument", str(exc))
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
