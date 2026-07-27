"""Fail-closed RunPod environment and full-dataset training preflight checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torchvision
import yaml

from cxr_poc.data.dataset import load_manifest_contract
from cxr_poc.data.manifest import ManifestError, load_manifest_settings
from cxr_poc.model.train import TrainingError, load_training_settings


class PreflightError(RuntimeError):
    """Raised when a RunPod environment is unsafe or incomplete for training."""


@dataclass(frozen=True)
class RuntimeSettings:
    """Pinned RunPod runtime and full-dataset expectations."""

    config_path: Path
    container_image: str
    python_version: str
    torch_version: str
    torchvision_version: str
    workspace_root: Path
    minimum_free_gb: float
    expected_image_count: int
    expected_patient_count: int
    metadata_sha256: str
    manifest_sha256: str
    requirements_lock: Path
    requirements_lock_sha256: str


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreflightError(f"Runtime section '{name}' must be a mapping.")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreflightError(f"Runtime value '{name}' must be a non-empty string.")
    return value.strip()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PreflightError(f"Runtime value '{name}' must be a positive integer.")
    return value


def load_runtime_settings(config_path: str | Path) -> RuntimeSettings:
    """Load the pinned RunPod contract."""

    resolved_path = Path(config_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise PreflightError(f"Runtime configuration does not exist: {resolved_path}")
    document = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    document = _mapping(document, "root")
    if document.get("schema_version") != 1:
        raise PreflightError("Unsupported RunPod runtime schema version.")
    container = _mapping(document.get("container"), "container")
    workspace = _mapping(document.get("workspace"), "workspace")
    dataset = _mapping(document.get("dataset"), "dataset")
    environment = _mapping(document.get("environment"), "environment")

    minimum_free_gb = workspace.get("minimum_free_gb")
    if (
        isinstance(minimum_free_gb, bool)
        or not isinstance(minimum_free_gb, (int, float))
        or minimum_free_gb <= 0
    ):
        raise PreflightError("Runtime value 'workspace.minimum_free_gb' must be positive.")
    metadata_sha256 = _string(dataset.get("metadata_sha256"), "dataset.metadata_sha256")
    manifest_sha256 = _string(dataset.get("manifest_sha256"), "dataset.manifest_sha256")
    for name, checksum in {
        "metadata": metadata_sha256,
        "manifest": manifest_sha256,
    }.items():
        if len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ):
            raise PreflightError(f"Runtime dataset {name} SHA-256 is invalid.")

    lock_path = Path(_string(environment.get("requirements_lock"), "environment.requirements_lock"))
    if not lock_path.is_absolute():
        lock_path = resolved_path.parent / lock_path
    return RuntimeSettings(
        config_path=resolved_path,
        container_image=_string(container.get("image"), "container.image"),
        python_version=_string(container.get("python_version"), "container.python_version"),
        torch_version=_string(container.get("torch_version"), "container.torch_version"),
        torchvision_version=_string(
            container.get("torchvision_version"), "container.torchvision_version"
        ),
        workspace_root=Path(_string(workspace.get("root"), "workspace.root"))
        .expanduser()
        .resolve(),
        minimum_free_gb=float(minimum_free_gb),
        expected_image_count=_positive_int(
            dataset.get("expected_image_count"), "dataset.expected_image_count"
        ),
        expected_patient_count=_positive_int(
            dataset.get("expected_patient_count"), "dataset.expected_patient_count"
        ),
        metadata_sha256=metadata_sha256,
        manifest_sha256=manifest_sha256,
        requirements_lock=lock_path.resolve(),
        requirements_lock_sha256=_string(
            environment.get("requirements_lock_sha256"),
            "environment.requirements_lock_sha256",
        ),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_version(value: str) -> str:
    return value.split("+", maxsplit=1)[0]


def _validate_locked_environment(lock_path: Path) -> int:
    """Verify every project lock entry without auditing unrelated base packages."""

    requirement_pattern = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)$")
    expected: dict[str, tuple[str, str]] = {}
    for line_number, raw_line in enumerate(lock_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = requirement_pattern.fullmatch(line)
        if match is None:
            raise PreflightError(
                f"Requirements lock line {line_number} is not an exact name==version pin."
            )
        distribution, version = match.groups()
        normalized_name = re.sub(r"[-_.]+", "-", distribution).lower()
        if normalized_name in expected:
            raise PreflightError(f"Requirements lock repeats distribution: {distribution}")
        expected[normalized_name] = (distribution, version)

    if not expected:
        raise PreflightError("Requirements lock contains no pinned distributions.")
    problems: list[str] = []
    for distribution, expected_version in expected.values():
        try:
            installed_version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{distribution} is missing (expected {expected_version})")
            continue
        if installed_version != expected_version:
            problems.append(f"{distribution}=={installed_version} (expected {expected_version})")
    if problems:
        raise PreflightError(f"Locked environment mismatch: {problems[:10]}")
    return len(expected)


def _require_within_workspace(path: Path, workspace_root: Path, name: str) -> None:
    if not path.resolve().is_relative_to(workspace_root):
        raise PreflightError(f"{name} must be stored under persistent {workspace_root}: {path}")


def _gpu_report(*, enforce_cuda: bool) -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    if enforce_cuda and not cuda_available:
        raise PreflightError("CUDA is unavailable; do not start GPU smoke or full training.")
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    nvidia_smi = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if shutil.which("nvidia-smi")
        else None
    )
    return {
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "device_count": len(devices),
        "devices": devices,
        "nvidia_smi": nvidia_smi.stdout.strip() if nvidia_smi else None,
    }


def _validate_full_dataset(runtime: RuntimeSettings, manifest_settings) -> dict[str, Any]:
    metadata_path = manifest_settings.metadata_csv
    images_dir = manifest_settings.images_dir
    if not metadata_path.is_file():
        raise PreflightError(f"Full metadata CSV is missing: {metadata_path}")
    if _sha256(metadata_path) != runtime.metadata_sha256:
        raise PreflightError("Full metadata CSV checksum does not match the pinned dataset.")
    if not images_dir.is_dir():
        raise PreflightError(f"Full image root is missing: {images_dir}")

    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    filename_column = manifest_settings.filename_column
    patient_column = manifest_settings.patient_id_column
    missing_columns = sorted({filename_column, patient_column} - set(metadata.columns))
    if missing_columns:
        raise PreflightError(f"Full metadata CSV is missing columns: {missing_columns}")
    metadata_filenames = set(metadata[filename_column].str.strip())
    if len(metadata) != runtime.expected_image_count or len(metadata_filenames) != len(metadata):
        raise PreflightError("Full metadata image count or filename uniqueness is incorrect.")
    patient_count = metadata[patient_column].str.strip().nunique()
    if patient_count != runtime.expected_patient_count:
        raise PreflightError("Full metadata patient count is incorrect.")

    discovered: set[str] = set()
    duplicate_filenames: list[str] = []
    for _directory, child_directories, child_filenames in os.walk(images_dir):
        child_directories.sort()
        child_filenames.sort()
        for filename in child_filenames:
            if Path(filename).suffix.lower() != ".png":
                continue
            if filename in discovered:
                duplicate_filenames.append(filename)
            discovered.add(filename)
    if duplicate_filenames:
        raise PreflightError(f"Duplicate image filename(s) found: {duplicate_filenames[:5]}")
    missing_images = metadata_filenames - discovered
    unexpected_images = discovered - metadata_filenames
    if missing_images or unexpected_images:
        raise PreflightError(
            "Full image inventory does not match metadata: "
            f"missing={len(missing_images)}, unexpected={len(unexpected_images)}."
        )

    manifest_path = (
        manifest_settings.manifests_dir
        / f"split_manifest_v{manifest_settings.manifest_version}.csv"
    )
    try:
        contract = load_manifest_contract(manifest_path, manifest_settings.labels)
    except ManifestError as error:
        raise PreflightError(str(error)) from error
    if len(contract.frame) != runtime.expected_image_count:
        raise PreflightError("Full split manifest does not contain every metadata image.")
    if contract.sha256 != runtime.manifest_sha256:
        raise PreflightError("Full split manifest checksum differs from the pinned local audit.")
    test_summary = contract.metadata.get("split_summary", {}).get("test", {})
    if test_summary.get("label_statistics_withheld") is not True:
        raise PreflightError("Full split manifest does not preserve the reserved-test policy.")
    return {
        "metadata_sha256": runtime.metadata_sha256,
        "image_count": len(discovered),
        "patient_count": patient_count,
        "manifest_sha256": runtime.manifest_sha256,
        "patient_isolation_verified": contract.metadata.get("patient_isolation_verified"),
        "test_statistics_withheld": True,
    }


def run_preflight(
    runtime_config: str | Path,
    training_config: str | Path,
    *,
    phase: str,
    enforce_cuda: bool = True,
    enforce_container: bool = True,
) -> dict[str, Any]:
    """Run environment checks and optionally the complete training-data audit."""

    if phase not in {"environment", "training"}:
        raise PreflightError("Preflight phase must be 'environment' or 'training'.")
    runtime = load_runtime_settings(runtime_config)
    try:
        training_settings = load_training_settings(training_config)
        manifest_settings = load_manifest_settings(training_config)
    except (TrainingError, ManifestError) as error:
        raise PreflightError(str(error)) from error

    if not runtime.workspace_root.is_dir() or not os.access(runtime.workspace_root, os.W_OK):
        raise PreflightError(
            f"Persistent workspace is missing or not writable: {runtime.workspace_root}"
        )
    for name, path in {
        "runtime config": runtime.config_path,
        "training config": training_settings.config_path,
        "metadata CSV": manifest_settings.metadata_csv,
        "image root": manifest_settings.images_dir,
        "manifest directory": manifest_settings.manifests_dir,
        "artifact directory": training_settings.artifacts_dir,
        "requirements lock": runtime.requirements_lock,
    }.items():
        _require_within_workspace(path, runtime.workspace_root, name)

    current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if current_python != runtime.python_version:
        raise PreflightError(
            f"Python {runtime.python_version} is required; found {current_python}."
        )
    if _normalized_version(torch.__version__) != runtime.torch_version:
        raise PreflightError(
            f"PyTorch {runtime.torch_version} is required; found {torch.__version__}."
        )
    if _normalized_version(torchvision.__version__) != runtime.torchvision_version:
        raise PreflightError(
            f"torchvision {runtime.torchvision_version} is required; "
            f"found {torchvision.__version__}."
        )
    if enforce_container and os.environ.get("CXR_CONTAINER_IMAGE") != runtime.container_image:
        raise PreflightError(
            "CXR_CONTAINER_IMAGE is missing or differs from the pinned image reference."
        )
    if enforce_cuda and training_settings.requested_device != "cuda":
        raise PreflightError("RunPod training configuration must explicitly request CUDA.")
    if not runtime.requirements_lock.is_file():
        raise PreflightError(f"Requirements lock is missing: {runtime.requirements_lock}")
    actual_lock_sha256 = _sha256(runtime.requirements_lock)
    if actual_lock_sha256 != runtime.requirements_lock_sha256:
        raise PreflightError("Requirements lock checksum differs from runtime.yaml.")
    locked_distribution_count = _validate_locked_environment(runtime.requirements_lock)

    disk = shutil.disk_usage(runtime.workspace_root)
    free_gb = disk.free / 1_000_000_000
    if free_gb < runtime.minimum_free_gb:
        raise PreflightError(
            f"Persistent workspace has {free_gb:.1f} GB free; "
            f"at least {runtime.minimum_free_gb:.1f} GB is required."
        )

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "passed",
        "phase": phase,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "container_image": os.environ.get("CXR_CONTAINER_IMAGE"),
        "workspace_root": str(runtime.workspace_root),
        "workspace_free_gb": round(free_gb, 2),
        "requirements_lock_sha256": actual_lock_sha256,
        "locked_distribution_count": locked_distribution_count,
        "gpu": _gpu_report(enforce_cuda=enforce_cuda),
        "dataset": None,
    }
    if phase == "training":
        report["dataset"] = _validate_full_dataset(runtime, manifest_settings)
    return report
