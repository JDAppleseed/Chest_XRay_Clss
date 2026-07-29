import json
import os
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from cxr_poc import runpod_budget
from cxr_poc.runpod_budget import (
    BudgetGuardError,
    BudgetPlan,
    calculate_budget_plan,
    load_cloud_budget_contract,
    supervise_training,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    budget = {
        "provider": "runpod",
        "maximum_total_usd": 50.0,
        "storage_overhead_reserve_usd": 5.0,
        "require_automatic_termination": True,
        "billing_increment_seconds": 60,
        "shutdown_buffer_seconds": 300,
        "interrupt_grace_seconds": 1,
        "terminate_grace_seconds": 1,
        "termination_hook_timeout_seconds": 5,
        "gpu_rate_max_age_hours": 24,
        "maximum_session_hours": 24,
    }
    budget.update(overrides)
    path = tmp_path / "training.yaml"
    path.write_text(
        yaml.safe_dump({"cloud_budget": budget}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _short_plan(seconds: int = 1) -> BudgetPlan:
    return BudgetPlan(
        gpu_hourly_rate_usd=Decimal("1.00"),
        gpu_rate_checked_at_utc=datetime.now(UTC),
        accrued_cost_usd=Decimal("0.00"),
        compute_budget_usd=Decimal("45.00"),
        maximum_billable_seconds=seconds + 60,
        maximum_training_runtime_seconds=seconds,
        maximum_compute_cost_usd=Decimal("0.02"),
    )


def test_contract_enforces_approved_cap_and_explicit_overhead_reserve(
    tmp_path: Path,
) -> None:
    with pytest.raises(BudgetGuardError, match="approved"):
        load_cloud_budget_contract(_write_config(tmp_path, maximum_total_usd=50.01))

    legacy = _write_config(tmp_path)
    config = yaml.safe_load(legacy.read_text(encoding="utf-8"))
    del config["cloud_budget"]["storage_overhead_reserve_usd"]
    config["cloud_budget"]["compute_reserve_usd"] = 5.0
    legacy.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(BudgetGuardError, match="storage_overhead_reserve_usd"):
        load_cloud_budget_contract(legacy)


def test_repository_highres_runpod_budget_contract_is_valid() -> None:
    contract = load_cloud_budget_contract(ROOT / "configs" / "highres_runpod.yaml")

    assert contract.provider == "runpod"
    assert contract.maximum_total_usd == Decimal("50.0")
    assert contract.storage_overhead_reserve_usd == Decimal("5.0")
    assert contract.require_automatic_termination is True
    assert contract.maximum_session_hours == 24


def test_plan_preserves_reserve_rounding_and_shutdown_buffer(tmp_path: Path) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    now = datetime(2026, 7, 29, 12, tzinfo=UTC)
    plan = calculate_budget_plan(
        contract,
        "0.79",
        now,
        accrued_cost_usd="5.00",
        now=now,
    )

    assert plan.accrued_cost_usd == Decimal("5.00")
    assert plan.compute_budget_usd == Decimal("40.0")
    assert plan.maximum_billable_seconds % 60 == 0
    assert plan.maximum_billable_seconds == 24 * 3600
    assert plan.maximum_training_runtime_seconds == plan.maximum_billable_seconds - 300
    assert plan.maximum_compute_cost_usd <= Decimal("40.0")

    with pytest.raises(BudgetGuardError, match="stale"):
        calculate_budget_plan(
            contract,
            "0.79",
            now - timedelta(hours=25),
            accrued_cost_usd="5.00",
            now=now,
        )


def test_plan_subtracts_accrued_cost_and_fails_when_cap_is_exhausted(
    tmp_path: Path,
) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    now = datetime(2026, 7, 29, 12, tzinfo=UTC)

    with pytest.raises(BudgetGuardError, match="nonnegative"):
        calculate_budget_plan(
            contract,
            "1.00",
            now,
            accrued_cost_usd="-0.01",
            now=now,
        )
    with pytest.raises(BudgetGuardError, match="exhausts"):
        calculate_budget_plan(
            contract,
            "1.00",
            now,
            accrued_cost_usd="45.00",
            now=now,
        )


def test_guard_refuses_to_launch_without_required_termination_hook(
    tmp_path: Path,
) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    side_effect = tmp_path / "should-not-exist"

    with pytest.raises(BudgetGuardError, match="does not stop RunPod billing"):
        supervise_training(
            ["/usr/bin/touch", str(side_effect)],
            contract=contract,
            plan=_short_plan(),
            report_path=tmp_path / "cost.json",
            rate_source="operator checked RunPod console",
            termination_hook=None,
        )
    assert not side_effect.exists()


def test_guard_writes_cost_report_and_invokes_external_hook(tmp_path: Path) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    marker = tmp_path / "hook-ran"
    report_path = tmp_path / "cost.json"

    result = supervise_training(
        [sys.executable, "-c", "pass"],
        contract=contract,
        plan=_short_plan(seconds=3),
        report_path=report_path,
        rate_source="operator checked RunPod console",
        termination_hook="/usr/bin/touch",
        termination_hook_arguments=[str(marker)],
        poll_interval_seconds=0.01,
    )

    assert result.reason == "training_completed"
    assert result.training_return_code == 0
    assert result.termination_hook_return_code == 0
    assert marker.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["cost"]["estimated_compute_usd"]
    assert report["plan"]["accrued_cost_usd"] == "0.00"
    assert report["cost"]["accrued_cost_usd"] == "0.00"
    assert report["termination"]["status"] == "hook_completed"
    assert report["termination"]["pod_billing_stop_verified"] is False
    assert report["limitations"]["stopping_training_stops_pod_billing"] is False
    assert report["training"]["command_recorded"] is False
    assert "operator checked" not in report_path.read_text(encoding="utf-8")


def test_post_launch_report_failure_cannot_bypass_termination_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    marker = tmp_path / "hook-ran"
    original_write_report = runpod_budget._write_report
    calls = 0

    def fail_after_initial_write(path: Path, report: dict[str, object]) -> None:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("simulated report storage failure")
        original_write_report(path, report)

    monkeypatch.setattr(runpod_budget, "_write_report", fail_after_initial_write)
    result = supervise_training(
        [sys.executable, "-c", "pass"],
        contract=contract,
        plan=_short_plan(seconds=3),
        report_path=tmp_path / "cost.json",
        rate_source="operator checked RunPod console",
        termination_hook="/usr/bin/touch",
        termination_hook_arguments=[str(marker)],
        poll_interval_seconds=0.01,
    )

    assert result.training_return_code == 0
    assert result.termination_hook_return_code == 0
    assert marker.is_file()


@pytest.mark.skipif(os.name != "posix", reason="process-group signals require POSIX")
def test_budget_timeout_interrupts_training_before_hook(tmp_path: Path) -> None:
    contract = load_cloud_budget_contract(_write_config(tmp_path))
    marker = tmp_path / "hook-ran"
    report_path = tmp_path / "cost.json"

    result = supervise_training(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        contract=contract,
        plan=_short_plan(seconds=1),
        report_path=report_path,
        rate_source="operator checked RunPod console",
        termination_hook="/usr/bin/touch",
        termination_hook_arguments=[str(marker)],
        poll_interval_seconds=0.02,
    )

    assert result.reason == "budget_runtime_limit"
    assert marker.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["training"]["signal_escalation"][0] == "SIGINT"
    assert report["training"]["elapsed_seconds"] < 10
    assert report["cost"]["estimated_compute_plus_full_reserve_usd"]
