"""Verify final model, evaluation, database, safety, and demo readiness."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Support the documented direct invocation from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cxr_poc.readiness import DemoReadinessAuditor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        default="cpu",
        help="Device used for strict model-bundle loading.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report path; generated artifacts must remain ignored.",
    )
    arguments = parser.parse_args(argv)

    report = DemoReadinessAuditor(
        arguments.config,
        device=arguments.device,
    ).audit()
    serialized = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)
    if arguments.output is not None:
        output_path = arguments.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if report.ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
