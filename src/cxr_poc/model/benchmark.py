"""Privacy-safe local runtime and inference benchmark reporting."""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field


class LatencySummary(BaseModel):
    """Distribution summary for measured end-to-end inference calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_count: int = Field(gt=0)
    mean_ms: float = Field(ge=0)
    median_ms: float = Field(ge=0)
    p95_ms: float = Field(ge=0)
    minimum_ms: float = Field(ge=0)
    maximum_ms: float = Field(ge=0)
    throughput_per_second: float = Field(gt=0)


class LocalRuntimeReport(BaseModel):
    """Non-identifying local hardware/backend capability report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    python_version: str
    operating_system: str
    machine_architecture: str
    torch_version: str
    mps_built: bool
    mps_available: bool
    active_classifier_backend: Literal["torch_cpu", "torch_mps", "torch_cuda"]


def summarize_latency(seconds: Sequence[float]) -> LatencySummary:
    """Summarize non-negative wall-clock durations."""

    values = np.asarray(tuple(seconds), dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("At least one latency sample is required.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Latency samples must be finite and non-negative.")
    mean_seconds = float(values.mean())
    return LatencySummary(
        sample_count=int(values.size),
        mean_ms=mean_seconds * 1000,
        median_ms=float(np.median(values)) * 1000,
        p95_ms=float(np.percentile(values, 95)) * 1000,
        minimum_ms=float(values.min()) * 1000,
        maximum_ms=float(values.max()) * 1000,
        throughput_per_second=float(1 / mean_seconds) if mean_seconds else float("inf"),
    )


def local_runtime_report(device: torch.device) -> LocalRuntimeReport:
    """Inspect only non-identifying backend facts needed for reproducibility."""

    backend = {
        "cpu": "torch_cpu",
        "mps": "torch_mps",
        "cuda": "torch_cuda",
    }.get(device.type)
    if backend is None:
        raise ValueError(f"Unsupported benchmark device: {device.type}")
    return LocalRuntimeReport(
        python_version=sys.version.split()[0],
        operating_system=platform.system(),
        machine_architecture=platform.machine(),
        torch_version=torch.__version__,
        mps_built=torch.backends.mps.is_built(),
        mps_available=torch.backends.mps.is_available(),
        active_classifier_backend=backend,
    )
