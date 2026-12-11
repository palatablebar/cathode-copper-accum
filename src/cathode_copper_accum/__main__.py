"""Module entrypoint for `python3 -m cathode_copper_accum`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def resolve_argv(argv: Sequence[str] | None = None) -> list[str]:
    """Resolve CLI arguments from explicit list, sys.argv, or environment default."""
    if argv is not None:
        return list(argv)
    explicit = list(sys.argv[1:])
    if explicit:
        return explicit
    default_cmd = os.environ.get("TANKHOUSE_DEFAULT_CMD", "").strip()
    if default_cmd:
        return default_cmd.split()
    return ["demo"]


def run_module_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Execute the cathode_copper_accum CLI entrypoint."""
    return main(resolve_argv(argv))


if __name__ == "__main__":
    raise SystemExit(run_module_entrypoint())
