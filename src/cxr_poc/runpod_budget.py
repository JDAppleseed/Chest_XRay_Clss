"""Fail-closed budget supervision for an operator-provisioned RunPod training job."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

APPROVED_MAX_TOTAL_USD = Decimal("50.00")


class BudgetGuardError(RuntimeError):
    """Raised when budget supervision cannot fail closed."""


@dataclass(frozen=True)
class CloudBudgetContract:
    """Validated repository-side cloud spending contract."""

    provider: str
    maximum_total_usd: Decimal
    storage_overhead_reserve_usd: Decimal
    require_automatic_termination: bool
    billing_increment_seconds: int
    shutdown_buffer_seconds: int
    interrupt_grace_seconds: int
    terminate_grace_seconds: int
    termination_hook_timeout_seconds: int
    gpu_rate_max_age_hours: int
    maximum_session_hours: int


@dataclass(frozen=True)
class BudgetPlan:
    """Conservative maximum runtime derived from the current hourly rate."""

    gpu_hourly_rate_usd: Decimal
    gpu_rate_checked_at_utc: datetime
    accrued_cost_usd: Decimal
    compute_budget_usd: Decimal
    maximum_billable_seconds: int
    maximum_training_runtime_seconds: int
    maximum_compute_cost_usd: Decimal


@dataclass(frozen=True)
class GuardResult:
    """Result of a supervised training subprocess."""

    report_path: Path
    training_return_code: int | None
    termination_hook_return_code: int | None
    reason: str


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise BudgetGuardError(f"{field} must be a decimal amount.")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise BudgetGuardError(f"{field} must be a decimal amount.") from error
    if not amount.is_finite():
        raise BudgetGuardError(f"{field} must be finite.")
    return amount


def _positive_integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise BudgetGuardError(f"{field} must be a positive integer.")
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise BudgetGuardError(f"{field} must be a positive integer.") from error
    if integer <= 0 or integer != value:
        raise BudgetGuardError(f"{field} must be a positive integer.")
    return integer


def load_cloud_budget_contract(config_path: str | Path) -> CloudBudgetContract:
    """Load and strictly validate ``cloud_budget`` in a training configuration."""

    path = Path(config_path).expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise BudgetGuardError(f"Could not load training configuration: {error}") from error
    if not isinstance(config, dict) or not isinstance(config.get("cloud_budget"), dict):
        raise BudgetGuardError("Training configuration must define a cloud_budget mapping.")
    budget = config["cloud_budget"]
    provider = budget.get("provider")
    if provider != "runpod":
        raise BudgetGuardError("cloud_budget.provider must be 'runpod'.")

    maximum = _decimal(budget.get("maximum_total_usd"), "maximum_total_usd")
    if maximum <= 0 or maximum > APPROVED_MAX_TOTAL_USD:
        raise BudgetGuardError(
            f"maximum_total_usd must be positive and no more than the approved "
            f"${APPROVED_MAX_TOTAL_USD:.2f} cap."
        )
    if "storage_overhead_reserve_usd" not in budget:
        raise BudgetGuardError(
            "cloud_budget.storage_overhead_reserve_usd is required; "
            "compute_reserve_usd is not a storage/overhead reserve."
        )
    reserve = _decimal(
        budget["storage_overhead_reserve_usd"],
        "storage_overhead_reserve_usd",
    )
    if reserve <= 0 or reserve >= maximum:
        raise BudgetGuardError(
            "storage_overhead_reserve_usd must be positive and less than maximum_total_usd."
        )
    if budget.get("require_automatic_termination") is not True:
        raise BudgetGuardError(
            "cloud_budget.require_automatic_termination must be true for paid training."
        )

    contract = CloudBudgetContract(
        provider=provider,
        maximum_total_usd=maximum,
        storage_overhead_reserve_usd=reserve,
        require_automatic_termination=True,
        billing_increment_seconds=_positive_integer(
            budget.get("billing_increment_seconds"),
            "billing_increment_seconds",
        ),
        shutdown_buffer_seconds=_positive_integer(
            budget.get("shutdown_buffer_seconds"),
            "shutdown_buffer_seconds",
        ),
        interrupt_grace_seconds=_positive_integer(
            budget.get("interrupt_grace_seconds"),
            "interrupt_grace_seconds",
        ),
        terminate_grace_seconds=_positive_integer(
            budget.get("terminate_grace_seconds"),
            "terminate_grace_seconds",
        ),
        termination_hook_timeout_seconds=_positive_integer(
            budget.get("termination_hook_timeout_seconds"),
            "termination_hook_timeout_seconds",
        ),
        gpu_rate_max_age_hours=_positive_integer(
            budget.get("gpu_rate_max_age_hours"),
            "gpu_rate_max_age_hours",
        ),
        maximum_session_hours=_positive_integer(
            budget.get("maximum_session_hours"),
            "maximum_session_hours",
        ),
    )
    if contract.billing_increment_seconds < 60:
        raise BudgetGuardError("billing_increment_seconds must be at least 60.")
    if contract.shutdown_buffer_seconds < contract.billing_increment_seconds:
        raise BudgetGuardError("shutdown_buffer_seconds must be at least one billing increment.")
    return contract


def parse_checked_at_utc(value: str) -> datetime:
    """Parse a timezone-aware ISO-8601 rate verification timestamp."""

    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise BudgetGuardError(
            "gpu_rate_checked_at_utc must be a timezone-aware ISO-8601 timestamp."
        ) from error
    if timestamp.tzinfo is None:
        raise BudgetGuardError(
            "gpu_rate_checked_at_utc must be a timezone-aware ISO-8601 timestamp."
        )
    return timestamp.astimezone(UTC)


def calculate_budget_plan(
    contract: CloudBudgetContract,
    gpu_hourly_rate_usd: str | Decimal,
    gpu_rate_checked_at_utc: datetime,
    *,
    accrued_cost_usd: str | Decimal,
    now: datetime | None = None,
) -> BudgetPlan:
    """Calculate a runtime that preserves reserve, billing, and shutdown headroom."""

    rate = _decimal(gpu_hourly_rate_usd, "gpu_hourly_rate_usd")
    if rate <= 0:
        raise BudgetGuardError("gpu_hourly_rate_usd must be positive.")
    accrued_cost = _decimal(accrued_cost_usd, "accrued_cost_usd")
    if accrued_cost < 0:
        raise BudgetGuardError("accrued_cost_usd must be nonnegative.")
    if gpu_rate_checked_at_utc.tzinfo is None:
        raise BudgetGuardError("gpu_rate_checked_at_utc must include a timezone.")
    checked_at = gpu_rate_checked_at_utc.astimezone(UTC)
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    if checked_at > current_time + timedelta(minutes=5):
        raise BudgetGuardError("The GPU rate verification timestamp is in the future.")
    if current_time - checked_at > timedelta(hours=contract.gpu_rate_max_age_hours):
        raise BudgetGuardError(
            "The supplied GPU rate is stale; verify the current hourly rate again."
        )

    compute_budget = (
        contract.maximum_total_usd - contract.storage_overhead_reserve_usd - accrued_cost
    )
    if compute_budget <= 0:
        raise BudgetGuardError(
            "Accrued cost plus the storage/overhead reserve exhausts the approved cap."
        )
    increment = Decimal(contract.billing_increment_seconds)
    cost_per_increment = rate * increment / Decimal(3600)
    increment_count = int(
        (compute_budget / cost_per_increment).to_integral_value(rounding=ROUND_FLOOR)
    )
    budget_billable_seconds = increment_count * contract.billing_increment_seconds
    session_billable_seconds = (
        contract.maximum_session_hours * 3600 // contract.billing_increment_seconds
    ) * contract.billing_increment_seconds
    maximum_billable_seconds = min(budget_billable_seconds, session_billable_seconds)
    training_seconds = maximum_billable_seconds - contract.shutdown_buffer_seconds
    if training_seconds <= 0:
        raise BudgetGuardError(
            "The configured budget cannot cover one guarded training interval at this rate."
        )
    maximum_compute_cost = (rate * Decimal(maximum_billable_seconds) / Decimal(3600)).quantize(
        Decimal("0.000001")
    )
    return BudgetPlan(
        gpu_hourly_rate_usd=rate,
        gpu_rate_checked_at_utc=checked_at,
        accrued_cost_usd=accrued_cost,
        compute_budget_usd=compute_budget,
        maximum_billable_seconds=maximum_billable_seconds,
        maximum_training_runtime_seconds=training_seconds,
        maximum_compute_cost_usd=maximum_compute_cost,
    )


def validate_termination_hook(path: str | Path | None, *, required: bool) -> Path | None:
    """Resolve an executable external Pod-termination hook without executing it."""

    if path is None:
        if required:
            raise BudgetGuardError(
                "Automatic Pod termination is required, but no termination hook is configured. "
                "The guard will not start training because stopping the subprocess does not stop "
                "RunPod billing."
            )
        return None
    hook = Path(path).expanduser()
    if not hook.is_absolute():
        raise BudgetGuardError("The termination hook must be an absolute executable path.")
    hook = hook.resolve()
    if not hook.is_file() or not os.access(hook, os.X_OK):
        raise BudgetGuardError(f"The termination hook is not executable: {hook}")
    return hook


def _json_safe_contract(contract: CloudBudgetContract) -> dict[str, Any]:
    output = asdict(contract)
    output["maximum_total_usd"] = str(contract.maximum_total_usd)
    output["storage_overhead_reserve_usd"] = str(contract.storage_overhead_reserve_usd)
    return output


def _json_safe_plan(plan: BudgetPlan) -> dict[str, Any]:
    return {
        "gpu_hourly_rate_usd": str(plan.gpu_hourly_rate_usd),
        "gpu_rate_checked_at_utc": plan.gpu_rate_checked_at_utc.isoformat(),
        "accrued_cost_usd": str(plan.accrued_cost_usd),
        "compute_budget_usd": str(plan.compute_budget_usd),
        "maximum_billable_seconds": plan.maximum_billable_seconds,
        "maximum_training_runtime_seconds": plan.maximum_training_runtime_seconds,
        "maximum_compute_cost_usd": str(plan.maximum_compute_cost_usd),
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_plan_report(
    contract: CloudBudgetContract,
    plan: BudgetPlan,
    *,
    rate_source: str,
) -> dict[str, Any]:
    """Build the common machine-readable report without exposing source text."""

    return {
        "schema_version": 1,
        "provider": contract.provider,
        "educational_only": True,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "planned",
        "contract": _json_safe_contract(contract),
        "plan": _json_safe_plan(plan),
        "gpu_rate_source_sha256": hashlib.sha256(rate_source.encode()).hexdigest(),
        "limitations": {
            "training_subprocess_only": True,
            "stopping_training_stops_pod_billing": False,
            "external_termination_hook_required": contract.require_automatic_termination,
            "pod_billing_stop_can_be_verified_by_guard": False,
        },
        "snapshot": {
            "automatic_snapshot_performed": False,
            "persistent_workspace_required": True,
            "guidance": (
                "Keep checkpoints on /workspace. After training, run "
                "scripts/snapshot_training_run.py, copy the verified archive off RunPod, "
                "and retain the cost report. A termination hook may stop the Pod before an "
                "interactive snapshot can be made."
            ),
        },
    }


def _send_process_group_signal(process: subprocess.Popen[Any], signal_number: int) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        return


def _wait_until_exit(process: subprocess.Popen[Any], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    return process.poll() is not None


def _stop_training_process(
    process: subprocess.Popen[Any],
    *,
    interrupt_grace_seconds: int,
    terminate_grace_seconds: int,
) -> list[str]:
    escalation: list[str] = []
    if process.poll() is not None:
        return escalation
    escalation.append("SIGINT")
    _send_process_group_signal(process, signal.SIGINT)
    if _wait_until_exit(process, interrupt_grace_seconds):
        return escalation
    escalation.append("SIGTERM")
    _send_process_group_signal(process, signal.SIGTERM)
    if _wait_until_exit(process, terminate_grace_seconds):
        return escalation
    escalation.append("SIGKILL")
    _send_process_group_signal(process, signal.SIGKILL)
    process.wait()
    return escalation


def _estimated_compute_cost(
    elapsed_seconds: float,
    *,
    rate: Decimal,
    billing_increment_seconds: int,
) -> tuple[int, Decimal]:
    increments = max(1, math.ceil(elapsed_seconds / billing_increment_seconds))
    billed_seconds = increments * billing_increment_seconds
    cost = (rate * Decimal(billed_seconds) / Decimal(3600)).quantize(Decimal("0.000001"))
    return billed_seconds, cost


def supervise_training(
    command: Sequence[str],
    *,
    contract: CloudBudgetContract,
    plan: BudgetPlan,
    report_path: str | Path,
    rate_source: str,
    termination_hook: str | Path | None,
    termination_hook_arguments: Sequence[str] = (),
    poll_interval_seconds: float = 1.0,
) -> GuardResult:
    """Supervise training, stop it at the budget deadline, then invoke termination."""

    if not command or not command[0]:
        raise BudgetGuardError("A training command is required.")
    if poll_interval_seconds <= 0:
        raise BudgetGuardError("poll_interval_seconds must be positive.")
    expected_plan = calculate_budget_plan(
        contract,
        plan.gpu_hourly_rate_usd,
        plan.gpu_rate_checked_at_utc,
        accrued_cost_usd=plan.accrued_cost_usd,
    )
    plan_is_safe = (
        plan.gpu_hourly_rate_usd == expected_plan.gpu_hourly_rate_usd
        and plan.gpu_rate_checked_at_utc == expected_plan.gpu_rate_checked_at_utc
        and plan.accrued_cost_usd == expected_plan.accrued_cost_usd
        and plan.compute_budget_usd == expected_plan.compute_budget_usd
        and 0
        < plan.maximum_training_runtime_seconds
        <= expected_plan.maximum_training_runtime_seconds
        and 0 < plan.maximum_billable_seconds <= expected_plan.maximum_billable_seconds
        and Decimal("0") < plan.maximum_compute_cost_usd <= expected_plan.maximum_compute_cost_usd
    )
    if not plan_is_safe:
        raise BudgetGuardError(
            "The supplied budget plan exceeds or conflicts with the validated contract "
            "and current rate."
        )
    hook = validate_termination_hook(
        termination_hook,
        required=contract.require_automatic_termination,
    )
    output_path = Path(report_path).expanduser().resolve()
    if output_path.exists() and not output_path.is_file():
        raise BudgetGuardError("The cost report path is not a regular file.")

    report = build_plan_report(contract, plan, rate_source=rate_source)
    report["status"] = "starting"
    report["training"] = {
        "executable_name": Path(command[0]).name,
        "argument_count": len(command),
        "argv_sha256": hashlib.sha256(
            json.dumps(list(command), separators=(",", ":")).encode()
        ).hexdigest(),
        "command_recorded": False,
        "return_code": None,
        "stop_reason": None,
        "signal_escalation": [],
    }
    report["termination"] = {
        "hook_configured": hook is not None,
        "hook_path_recorded": False,
        "status": "pending",
        "return_code": None,
        "pod_billing_stop_verified": False,
    }
    report_write_failures: list[str] = []

    def _write_after_launch() -> None:
        """Never let a reporting failure bypass process cleanup or Pod termination."""

        try:
            _write_report(output_path, report)
        except OSError as error:
            report_write_failures.append(type(error).__name__)

    # This write remains fail-closed because no child process has started yet.
    _write_report(output_path, report)

    started_wall = datetime.now(UTC)
    started_monotonic = time.monotonic()
    process: subprocess.Popen[Any] | None = None
    reason = "launch_failed"
    process_return_code: int | None = None
    escalation: list[str] = []
    received_signal: int | None = None
    previous_handlers: dict[int, Any] = {}

    def _record_signal(signal_number: int, _frame: Any) -> None:
        nonlocal received_signal
        received_signal = signal_number

    if threading.current_thread() is threading.main_thread():
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signal_number] = signal.getsignal(signal_number)
            signal.signal(signal_number, _record_signal)

    try:
        process = subprocess.Popen(list(command), start_new_session=True)
        report["status"] = "running"
        report["training"]["pid_recorded"] = False
        report["started_at_utc"] = started_wall.isoformat()
        _write_after_launch()
        deadline = started_monotonic + plan.maximum_training_runtime_seconds
        while process.poll() is None:
            if received_signal is not None:
                reason = f"guard_received_{signal.Signals(received_signal).name}"
                escalation = _stop_training_process(
                    process,
                    interrupt_grace_seconds=contract.interrupt_grace_seconds,
                    terminate_grace_seconds=contract.terminate_grace_seconds,
                )
                break
            if time.monotonic() >= deadline:
                reason = "budget_runtime_limit"
                escalation = _stop_training_process(
                    process,
                    interrupt_grace_seconds=contract.interrupt_grace_seconds,
                    terminate_grace_seconds=contract.terminate_grace_seconds,
                )
                break
            time.sleep(
                min(
                    poll_interval_seconds,
                    max(0.01, deadline - time.monotonic()),
                )
            )
        process_return_code = process.wait()
        if reason == "launch_failed":
            reason = "training_completed" if process_return_code == 0 else "training_failed"
    except OSError as error:
        report["training"]["launch_error_type"] = type(error).__name__
        reason = "launch_failed"
        if process is not None and process.poll() is None:
            escalation = _stop_training_process(
                process,
                interrupt_grace_seconds=contract.interrupt_grace_seconds,
                terminate_grace_seconds=contract.terminate_grace_seconds,
            )
            process_return_code = process.wait()
    finally:
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)

    ended_wall = datetime.now(UTC)
    elapsed_seconds = max(0.0, time.monotonic() - started_monotonic)
    billed_seconds, estimated_cost = _estimated_compute_cost(
        elapsed_seconds,
        rate=plan.gpu_hourly_rate_usd,
        billing_increment_seconds=contract.billing_increment_seconds,
    )
    accounted_total = (
        plan.accrued_cost_usd + estimated_cost + contract.storage_overhead_reserve_usd
    ).quantize(Decimal("0.000001"))
    report["status"] = reason
    report["ended_at_utc"] = ended_wall.isoformat()
    report["training"].update(
        {
            "return_code": process_return_code,
            "stop_reason": reason,
            "signal_escalation": escalation,
            "elapsed_seconds": round(elapsed_seconds, 6),
        }
    )
    report["cost"] = {
        "billing_increment_seconds": contract.billing_increment_seconds,
        "estimated_billed_compute_seconds": billed_seconds,
        "estimated_compute_usd": str(estimated_cost),
        "accrued_cost_usd": str(plan.accrued_cost_usd),
        "storage_overhead_reserve_usd": str(contract.storage_overhead_reserve_usd),
        "estimated_compute_plus_full_reserve_usd": str(accounted_total),
        "maximum_total_usd": str(contract.maximum_total_usd),
        "provider_invoice_is_authoritative": True,
    }
    report["termination"]["status"] = "invoking"
    _write_after_launch()

    hook_return_code: int | None = None
    if hook is not None:
        try:
            hook_result = subprocess.run(
                [str(hook), *termination_hook_arguments],
                check=False,
                timeout=contract.termination_hook_timeout_seconds,
            )
            hook_return_code = hook_result.returncode
            report["termination"]["return_code"] = hook_return_code
            report["termination"]["status"] = (
                "hook_completed" if hook_return_code == 0 else "hook_failed"
            )
        except subprocess.TimeoutExpired:
            report["termination"]["status"] = "hook_timed_out"
        except OSError as error:
            report["termination"]["status"] = "hook_launch_failed"
            report["termination"]["error_type"] = type(error).__name__
    else:
        report["termination"]["status"] = "not_configured"

    guard_elapsed_seconds = max(0.0, time.monotonic() - started_monotonic)
    billed_seconds, estimated_cost = _estimated_compute_cost(
        guard_elapsed_seconds,
        rate=plan.gpu_hourly_rate_usd,
        billing_increment_seconds=contract.billing_increment_seconds,
    )
    accounted_total = (
        plan.accrued_cost_usd + estimated_cost + contract.storage_overhead_reserve_usd
    ).quantize(Decimal("0.000001"))
    report["cost"].update(
        {
            "guard_elapsed_through_hook_seconds": round(guard_elapsed_seconds, 6),
            "estimated_billed_compute_seconds": billed_seconds,
            "estimated_compute_usd": str(estimated_cost),
            "estimated_compute_plus_full_reserve_usd": str(accounted_total),
            "within_configured_cap_at_last_observation": (
                accounted_total <= contract.maximum_total_usd
            ),
        }
    )
    report["termination"]["pod_billing_stop_verified"] = False
    report["reporting"] = {
        "post_launch_write_failure_count": len(report_write_failures),
        "post_launch_write_failure_types": sorted(set(report_write_failures)),
        "report_complete": not report_write_failures,
    }
    _write_after_launch()
    return GuardResult(
        report_path=output_path,
        training_return_code=process_return_code,
        termination_hook_return_code=hook_return_code,
        reason=reason,
    )
