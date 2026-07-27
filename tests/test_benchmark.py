from __future__ import annotations

import pytest
import torch

from cxr_poc.model.benchmark import local_runtime_report, summarize_latency


def test_latency_summary_reports_distribution_and_throughput() -> None:
    summary = summarize_latency((0.01, 0.02, 0.03))

    assert summary.sample_count == 3
    assert summary.mean_ms == pytest.approx(20)
    assert summary.median_ms == pytest.approx(20)
    assert summary.minimum_ms == pytest.approx(10)
    assert summary.maximum_ms == pytest.approx(30)
    assert summary.throughput_per_second == pytest.approx(50)


def test_runtime_report_contains_no_host_identity_fields() -> None:
    report = local_runtime_report(torch.device("cpu"))
    serialized = report.model_dump()

    assert report.active_classifier_backend == "torch_cpu"
    assert "serial" not in serialized
    assert "uuid" not in serialized
    assert "user" not in serialized
    assert "hostname" not in serialized
