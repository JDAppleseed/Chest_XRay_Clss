"""Verified, non-destructive snapshots of persistent training-run artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES, BUNDLE_TEST_PREDICTION_FILES

REQUIRED_RUN_FILES = (
    "best_model.pt",
    "last_checkpoint.pt",
    "config.yaml",
    "environment.txt",
    "labels.json",
    "thresholds.json",
    "training_manifest.json",
    "validation_metrics.json",
)


class SnapshotError(RuntimeError):
    """Raised when a run cannot be safely snapshotted and verified."""


@dataclass(frozen=True)
class SnapshotOutputs:
    """Created archive, checksum, and inventory paths."""

    archive_path: Path
    checksum_path: Path
    manifest_path: Path
    archive_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_snapshot(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    timestamp: str | None = None,
    require_final_bundle: bool = False,
) -> SnapshotOutputs:
    """Create and verify a content-addressed archive without changing the run."""

    source = Path(run_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise SnapshotError(f"Training run directory does not exist: {source}")
    missing = [name for name in REQUIRED_RUN_FILES if not (source / name).is_file()]
    if missing:
        raise SnapshotError(f"Training run is missing required artifacts: {missing}")
    if require_final_bundle:
        final_paths = [
            source / "test_metrics.json",
            source / "model_bundle" / "bundle_manifest.json",
            *(source / "model_bundle" / name for name in BUNDLE_REQUIRED_FILES),
            *(source / "model_bundle" / name for name in BUNDLE_TEST_PREDICTION_FILES),
        ]
        missing_final = [
            path.relative_to(source).as_posix() for path in final_paths if not path.is_file()
        ]
        if missing_final:
            raise SnapshotError(f"Final model bundle is incomplete: {missing_final}")
    if destination.is_relative_to(source):
        raise SnapshotError("Snapshot output directory cannot be inside the source run.")

    files = sorted(path for path in source.rglob("*") if path.is_file())
    symlinks = [path for path in source.rglob("*") if path.is_symlink()]
    if symlinks:
        raise SnapshotError(f"Training run contains unsupported symbolic links: {symlinks[:5]}")
    inventory = {
        "schema_version": 1,
        "educational_only": True,
        "source_run": str(source),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "files": [
            {
                "path": path.relative_to(source).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ],
    }
    inventory_bytes = (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode()

    stamp = timestamp or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not stamp.replace("-", "").replace("T", "").replace("Z", "").isalnum():
        raise SnapshotError("Snapshot timestamp contains unsupported characters.")
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / f"{source.name}-{stamp}.tar.gz"
    manifest_path = archive_path.with_suffix(".manifest.json")
    checksum_path = archive_path.with_suffix(".sha256")
    for output in (archive_path, manifest_path, checksum_path):
        if output.exists():
            raise SnapshotError(f"Refusing to overwrite existing snapshot output: {output}")

    with tarfile.open(archive_path, mode="x:gz") as archive:
        for path in files:
            archive.add(path, arcname=f"{source.name}/{path.relative_to(source).as_posix()}")
        manifest_info = tarfile.TarInfo(f"{source.name}/SNAPSHOT_MANIFEST.json")
        manifest_info.size = len(inventory_bytes)
        manifest_info.mtime = 0
        archive.addfile(manifest_info, io.BytesIO(inventory_bytes))

    expected_members = {f"{source.name}/{path.relative_to(source).as_posix()}" for path in files}
    expected_members.add(f"{source.name}/SNAPSHOT_MANIFEST.json")
    with tarfile.open(archive_path, mode="r:gz") as archive:
        actual_members = {member.name for member in archive.getmembers() if member.isfile()}
    if actual_members != expected_members:
        raise SnapshotError("Snapshot archive inventory verification failed.")

    archive_sha256 = _sha256(archive_path)
    manifest_path.write_bytes(inventory_bytes)
    checksum_path.write_text(f"{archive_sha256}  {archive_path.name}\n", encoding="utf-8")
    return SnapshotOutputs(
        archive_path=archive_path,
        checksum_path=checksum_path,
        manifest_path=manifest_path,
        archive_sha256=archive_sha256,
    )
