"""Configuration loading for the local Milestone 6 demonstration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class LocalDemoSettingsError(ValueError):
    """Raised when local demo configuration is missing or unsafe."""


@dataclass(frozen=True)
class LocalDemoSettings:
    """Validated paths and deterministic local-demo options."""

    config_path: Path
    bundle_dir: Path
    database_path: Path
    patient_count: int
    synthetic_seed: int
    inference_device: str
    demo_manifest_path: Path
    demo_image_dir: Path
    demo_source_dataset: str
    demo_subject_image_overrides: dict[str, str]
    terminal_preview_width: int
    terminal_truecolor: bool


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LocalDemoSettingsError(f"Configuration section '{name}' must be a mapping.")
    return value


def _resolve_path(value: Any, name: str, project_root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise LocalDemoSettingsError(f"Configuration value '{name}' must be a path string.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def load_local_demo_settings(config_path: str | Path) -> LocalDemoSettings:
    """Load a local config and keep generated data under ignored artifacts."""

    resolved_config = Path(config_path).expanduser().resolve()
    if not resolved_config.is_file():
        raise LocalDemoSettingsError(f"Local demo config does not exist: {resolved_config}")
    try:
        root = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise LocalDemoSettingsError(f"Could not parse local demo config: {error}") from error
    root = _require_mapping(root, "root")
    project = _require_mapping(root.get("project"), "project")
    paths = _require_mapping(root.get("paths"), "paths")
    synthetic = _require_mapping(root.get("synthetic"), "synthetic")
    inference = _require_mapping(root.get("inference"), "inference")
    demo_images_raw = root.get("demo_images", {})
    demo_images = _require_mapping(demo_images_raw, "demo_images")

    if project.get("educational_only") is not True:
        raise LocalDemoSettingsError("Local demo configuration must be educational-only.")
    project_root = resolved_config.parent.parent
    bundle_dir = _resolve_path(paths.get("bundle_dir"), "paths.bundle_dir", project_root)
    database_path = _resolve_path(paths.get("database_path"), "paths.database_path", project_root)
    artifacts_root = (project_root / "artifacts").resolve()
    if not database_path.is_relative_to(artifacts_root):
        raise LocalDemoSettingsError("The SQLite database must remain under ignored artifacts/.")
    if database_path.suffix not in {".sqlite", ".sqlite3", ".db"}:
        raise LocalDemoSettingsError("Database path must use .sqlite, .sqlite3, or .db.")

    patient_count = synthetic.get("patient_count")
    synthetic_seed = synthetic.get("seed")
    if (
        isinstance(patient_count, bool)
        or not isinstance(patient_count, int)
        or not 1 <= patient_count <= 1000
    ):
        raise LocalDemoSettingsError("synthetic.patient_count must be from 1 to 1000.")
    if isinstance(synthetic_seed, bool) or not isinstance(synthetic_seed, int):
        raise LocalDemoSettingsError("synthetic.seed must be an integer.")
    inference_device = inference.get("device")
    if inference_device not in {"auto", "cpu", "mps", "cuda"}:
        raise LocalDemoSettingsError("inference.device must be auto, cpu, mps, or cuda.")
    demo_manifest_path = _resolve_path(
        demo_images.get("manifest_path", "data/manifests/split_manifest_v1.csv"),
        "demo_images.manifest_path",
        project_root,
    )
    demo_image_dir = _resolve_path(
        demo_images.get("image_dir", "data/raw/images"),
        "demo_images.image_dir",
        project_root,
    )
    demo_source_dataset = demo_images.get(
        "source_dataset",
        "NIH ChestX-ray14 local smoke subset",
    )
    if (
        not isinstance(demo_source_dataset, str)
        or not demo_source_dataset.strip()
        or len(demo_source_dataset.strip()) > 128
    ):
        raise LocalDemoSettingsError("demo_images.source_dataset must contain 1 to 128 characters.")
    subject_overrides_raw = demo_images.get("subject_image_overrides", {})
    subject_overrides = _require_mapping(
        subject_overrides_raw,
        "demo_images.subject_image_overrides",
    )
    for patient_key, filename in subject_overrides.items():
        if (
            not isinstance(patient_key, str)
            or not patient_key.startswith("SYN-")
            or len(patient_key) != 10
            or not patient_key[4:].isdigit()
        ):
            raise LocalDemoSettingsError(
                "demo_images.subject_image_overrides keys must use SYN-000001 format."
            )
        if (
            not isinstance(filename, str)
            or filename != Path(filename).name
            or Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}
        ):
            raise LocalDemoSettingsError(
                "demo_images.subject_image_overrides values must be image filenames."
            )
    terminal_preview_width = demo_images.get("terminal_preview_width", 56)
    if (
        isinstance(terminal_preview_width, bool)
        or not isinstance(terminal_preview_width, int)
        or not 24 <= terminal_preview_width <= 80
    ):
        raise LocalDemoSettingsError("demo_images.terminal_preview_width must be from 24 to 80.")
    terminal_truecolor = demo_images.get("terminal_truecolor", False)
    if not isinstance(terminal_truecolor, bool):
        raise LocalDemoSettingsError("demo_images.terminal_truecolor must be true or false.")

    return LocalDemoSettings(
        config_path=resolved_config,
        bundle_dir=bundle_dir,
        database_path=database_path,
        patient_count=patient_count,
        synthetic_seed=synthetic_seed,
        inference_device=inference_device,
        demo_manifest_path=demo_manifest_path,
        demo_image_dir=demo_image_dir,
        demo_source_dataset=demo_source_dataset.strip(),
        demo_subject_image_overrides=dict(subject_overrides),
        terminal_preview_width=terminal_preview_width,
        terminal_truecolor=terminal_truecolor,
    )
