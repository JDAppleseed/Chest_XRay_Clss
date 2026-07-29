"""Plan or supervise one RunPod training command under the approved cloud budget."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from cxr_poc.runpod_budget import (
    BudgetGuardError,
    build_plan_report,
    calculate_budget_plan,
    load_cloud_budget_contract,
    parse_checked_at_utc,
    supervise_training,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/highres_runpod.yaml"))
    parser.add_argument("--gpu-hourly-rate-usd", required=True)
    parser.add_argument(
        "--accrued-cost-usd",
        required=True,
        help="Nonnegative RunPod spend already incurred within this $50 budget round.",
    )
    parser.add_argument(
        "--gpu-rate-checked-at-utc",
        required=True,
        help="Timezone-aware ISO-8601 time at which the operator verified current RunPod pricing.",
    )
    parser.add_argument(
        "--gpu-rate-source",
        required=True,
        help="Pricing source description; only its SHA-256 is persisted to avoid leaking URLs.",
    )
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--termination-hook",
        type=Path,
        help="Absolute executable that stops/terminates the Pod through an external API.",
    )
    parser.add_argument(
        "--termination-hook-arg",
        action="append",
        default=[],
        help="Non-secret argument passed directly to the hook; repeat as needed.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate and write the cost plan without launching training or requiring a hook.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Training command following '--'. It is executed without a shell.",
    )
    arguments = parser.parse_args(argv)

    try:
        contract = load_cloud_budget_contract(arguments.config)
        checked_at = parse_checked_at_utc(arguments.gpu_rate_checked_at_utc)
        plan = calculate_budget_plan(
            contract,
            arguments.gpu_hourly_rate_usd,
            checked_at,
            accrued_cost_usd=arguments.accrued_cost_usd,
            now=datetime.now(UTC),
        )
        if arguments.plan_only:
            report = build_plan_report(
                contract,
                plan,
                rate_source=arguments.gpu_rate_source,
            )
            report_path = arguments.report.expanduser().resolve()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report["plan"], indent=2, sort_keys=True))
            print("Plan only: no training subprocess or cloud resource was started.")
            return 0

        command = list(arguments.command)
        if command and command[0] == "--":
            command = command[1:]
        result = supervise_training(
            command,
            contract=contract,
            plan=plan,
            report_path=arguments.report,
            rate_source=arguments.gpu_rate_source,
            termination_hook=arguments.termination_hook,
            termination_hook_arguments=arguments.termination_hook_arg,
        )
    except (BudgetGuardError, OSError) as error:
        parser.exit(2, f"RunPod budget guard refused to start: {error}\n")

    print(f"Cost report: {result.report_path}")
    print(
        "The training subprocess was supervised. Only the external termination hook can "
        "stop Pod billing; verify Pod state and the provider invoice independently."
    )
    if result.termination_hook_return_code != 0:
        return 3
    return result.training_return_code or 0


if __name__ == "__main__":
    raise SystemExit(main())
