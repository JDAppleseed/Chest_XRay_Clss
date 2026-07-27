"""Verify the pinned RunPod environment and full training inputs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cxr_poc.model.runpod_preflight import PreflightError, run_preflight


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runpod/runtime.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/full_train.yaml"))
    parser.add_argument("--phase", choices=("environment", "training"), required=True)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args(argv)

    try:
        report = run_preflight(
            arguments.runtime,
            arguments.config,
            phase=arguments.phase,
        )
        content = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if arguments.report:
            report_path = arguments.report.expanduser().resolve()
            workspace_root = Path(report["workspace_root"])
            if not report_path.is_relative_to(workspace_root):
                raise PreflightError("Preflight reports must be written under /workspace.")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(content, encoding="utf-8")
    except (PreflightError, OSError, pd.errors.ParserError) as error:
        parser.exit(2, f"RunPod preflight failed: {error}\n")

    print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
