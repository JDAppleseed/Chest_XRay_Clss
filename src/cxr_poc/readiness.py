"""Read-only final readiness audit for model, evaluation, and demo workflow."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, inspect, select

from cxr_poc import SAFETY_NOTICE
from cxr_poc.database.models import (
    ClinicalDraftRecord,
    ClinicianReview,
    ClinicianSummaryApproval,
    ImagingStudy,
    ModelPrediction,
    PatientMessage,
    PredictionFinding,
    SyntheticPatient,
    ToolExecutionLog,
)
from cxr_poc.database.repository import Database
from cxr_poc.database.settings import LocalDemoSettings, load_local_demo_settings
from cxr_poc.llm.schemas import ClinicalDraft, PatientMessageDraft, WorkflowState
from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES
from cxr_poc.model.inference import LocalModelBundle
from cxr_poc.workflow.service import WorkflowService

REQUIRED_METRICS = ("auroc", "auprc", "precision", "recall", "f1")
REQUIRED_TABLES = {
    "synthetic_patients",
    "imaging_studies",
    "model_predictions",
    "prediction_findings",
    "prediction_localizations",
    "clinician_reviews",
    "llm_drafts",
    "llm_tool_logs",
    "clinician_summary_approvals",
    "patient_messages",
}


class ReadinessError(RuntimeError):
    """Raised when an audited contract is incomplete or inconsistent."""


class ReadinessCheck(BaseModel):
    """One named audit result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    status: Literal["pass", "fail"]
    details: str


class DemoReadinessReport(BaseModel):
    """Machine-readable final readiness evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    created_at_utc: datetime
    educational_only: Literal[True] = True
    clinical_use: Literal[False] = False
    safety_notice: str = SAFETY_NOTICE
    ready: bool
    config_path: str
    bundle_manifest_sha256: str | None
    model_version: str | None
    training_manifest_sha256: str | None
    completed_study_id: str | None
    checks: tuple[ReadinessCheck, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReadinessError(f"Could not read valid JSON from {path}: {error}") from error


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReadinessError(f"{name} must be a JSON object.")
    return value


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ReadinessError(f"{name} must be a JSON array.")
    return value


def _metric(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ReadinessError(f"{name} must be a finite value from 0 to 1.")
    return float(value)


class DemoReadinessAuditor:
    """Aggregate independent fail-closed checks without changing persisted state."""

    def __init__(
        self,
        config_path: str | Path,
        *,
        device: str = "cpu",
        bundle_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.config_path = Path(config_path).expanduser().resolve()
        self.device = device
        self.bundle_loader = bundle_loader or (
            lambda path: LocalModelBundle.load(path, device=device)
        )
        self._checks: list[ReadinessCheck] = []
        self._settings: LocalDemoSettings | None = None
        self._bundle_data: dict[str, Any] | None = None
        self._bundle_manifest_sha256: str | None = None
        self._model_version: str | None = None
        self._training_manifest_sha256: str | None = None
        self._completed_study_id: str | None = None

    def audit(self) -> DemoReadinessReport:
        """Run every independent readiness check and return one report."""

        self._run("configuration", self._check_configuration)
        self._run("bundle_integrity", self._check_bundle_integrity)
        self._run("strict_model_load", self._check_strict_model_load)
        self._run("evaluation_contract", self._check_evaluation_contract)
        self._run("database_contract", self._check_database_contract)
        self._run("approval_gated_workflow", self._check_approval_gated_workflow)
        self._run("cli_entrypoint", self._check_cli_entrypoint)
        return DemoReadinessReport(
            created_at_utc=datetime.now(UTC),
            ready=all(check.status == "pass" for check in self._checks),
            config_path=str(self.config_path),
            bundle_manifest_sha256=self._bundle_manifest_sha256,
            model_version=self._model_version,
            training_manifest_sha256=self._training_manifest_sha256,
            completed_study_id=self._completed_study_id,
            checks=tuple(self._checks),
        )

    def _run(self, name: str, check: Callable[[], str]) -> None:
        try:
            details = check()
        except Exception as error:
            self._checks.append(ReadinessCheck(name=name, status="fail", details=str(error)))
        else:
            self._checks.append(ReadinessCheck(name=name, status="pass", details=details))

    def _require_settings(self) -> LocalDemoSettings:
        if self._settings is None:
            raise ReadinessError("Configuration check did not pass.")
        return self._settings

    def _require_bundle_data(self) -> dict[str, Any]:
        if self._bundle_data is None:
            raise ReadinessError("Bundle-integrity check did not pass.")
        return self._bundle_data

    def _check_configuration(self) -> str:
        settings = load_local_demo_settings(self.config_path)
        if settings.database_path.exists() is not True:
            raise ReadinessError(f"Demo database does not exist: {settings.database_path}")
        if settings.bundle_dir.is_dir() is not True:
            raise ReadinessError(f"Model bundle directory does not exist: {settings.bundle_dir}")
        self._settings = settings
        return "Educational-only local configuration and ignored artifact paths passed."

    def _check_bundle_integrity(self) -> str:
        settings = self._require_settings()
        bundle_dir = settings.bundle_dir
        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest = _mapping(_load_json(manifest_path), "bundle_manifest")
        if manifest.get("schema_version") != 1:
            raise ReadinessError("Bundle schema version must be 1.")
        if (
            manifest.get("educational_only") is not True
            or manifest.get("clinical_use") is not False
        ):
            raise ReadinessError("Bundle safety flags are invalid.")
        if manifest.get("test_evaluated_after_threshold_freeze") is not True:
            raise ReadinessError("Bundle does not prove test-after-threshold-freeze.")
        if manifest.get("required_files") != list(BUNDLE_REQUIRED_FILES):
            raise ReadinessError("Bundle required-file contract is incomplete.")
        file_hashes = _mapping(manifest.get("file_sha256"), "bundle file hashes")
        if set(file_hashes) != set(BUNDLE_REQUIRED_FILES):
            raise ReadinessError("Bundle file-hash keys are incomplete.")
        for filename in BUNDLE_REQUIRED_FILES:
            path = bundle_dir / filename
            if not path.is_file():
                raise ReadinessError(f"Bundle file is missing: {filename}")
            if _sha256(path) != file_hashes[filename]:
                raise ReadinessError(f"Bundle checksum mismatch: {filename}")

        labels = _list(_load_json(bundle_dir / "labels.json"), "labels")
        thresholds = _mapping(_load_json(bundle_dir / "thresholds.json"), "thresholds")
        if len(labels) != 14 or len(set(labels)) != 14:
            raise ReadinessError("Bundle must contain exactly 14 unique labels.")
        if set(thresholds) != set(labels):
            raise ReadinessError("Threshold keys differ from the label contract.")
        for label in labels:
            _metric(thresholds[label], f"thresholds.{label}")

        training = _mapping(
            _load_json(bundle_dir / "training_manifest.json"),
            "training_manifest",
        )
        manifest_sha256 = manifest.get("manifest_sha256")
        if (
            not isinstance(manifest_sha256, str)
            or training.get("manifest_sha256") != manifest_sha256
        ):
            raise ReadinessError("Training and bundle manifest checksums differ.")
        if training.get("training_phase_test_split_evaluated") is not False:
            raise ReadinessError("Training phase did not preserve the test split.")
        if training.get("final_test_evaluated_after_threshold_freeze") is not True:
            raise ReadinessError("Final test evaluation timing is not proven.")
        if training.get("label_order") != labels:
            raise ReadinessError("Training label order differs from bundle labels.")

        self._bundle_manifest_sha256 = _sha256(manifest_path)
        self._training_manifest_sha256 = manifest_sha256
        self._model_version = str(manifest.get("model_version"))
        self._bundle_data = {
            "manifest": manifest,
            "labels": labels,
            "thresholds": thresholds,
            "training": training,
        }
        return (
            f"Verified {len(BUNDLE_REQUIRED_FILES)} required files, 14 labels, "
            "frozen thresholds, safety flags, and manifest provenance."
        )

    def _check_strict_model_load(self) -> str:
        settings = self._require_settings()
        bundle_data = self._require_bundle_data()
        loaded = self.bundle_loader(settings.bundle_dir)
        labels = tuple(bundle_data["labels"])
        thresholds = bundle_data["thresholds"]
        if tuple(loaded.labels) != labels:
            raise ReadinessError("Strictly loaded model label order differs.")
        if loaded.thresholds != thresholds:
            raise ReadinessError("Strictly loaded model thresholds differ.")
        if loaded.model_version != self._model_version:
            raise ReadinessError("Strictly loaded model version differs.")
        if loaded.bundle_manifest_sha256 != self._bundle_manifest_sha256:
            raise ReadinessError("Strictly loaded bundle-manifest checksum differs.")
        return f"Strict classifier state load passed on requested device '{self.device}'."

    def _check_evaluation_contract(self) -> str:
        settings = self._require_settings()
        bundle_data = self._require_bundle_data()
        labels = bundle_data["labels"]
        thresholds = bundle_data["thresholds"]
        training = bundle_data["training"]
        split_summary = _mapping(training.get("split_summary"), "split_summary")

        for split in ("train", "validation", "test"):
            summary = _mapping(split_summary.get(split), f"split_summary.{split}")
            if not isinstance(summary.get("image_count"), int) or summary["image_count"] < 1:
                raise ReadinessError(f"{split} image count is invalid.")
            if not isinstance(summary.get("patient_count"), int) or summary["patient_count"] < 1:
                raise ReadinessError(f"{split} patient count is invalid.")
        if split_summary["test"].get("label_statistics_withheld") is not True:
            raise ReadinessError("Training manifest did not withhold test statistics.")

        for split, threshold_source in (
            ("validation", "validation_max_f1"),
            ("test", "validation_frozen"),
        ):
            metrics = _mapping(
                _load_json(settings.bundle_dir / f"{split}_metrics.json"),
                f"{split}_metrics",
            )
            if metrics.get("split") != split:
                raise ReadinessError(f"{split} metrics split marker differs.")
            if metrics.get("manifest_sha256", self._training_manifest_sha256) != (
                self._training_manifest_sha256
            ):
                raise ReadinessError(f"{split} metrics manifest checksum differs.")
            if metrics.get("image_count") != split_summary[split]["image_count"]:
                raise ReadinessError(f"{split} metrics image count differs.")
            if (
                isinstance(metrics.get("loss"), bool)
                or not isinstance(metrics.get("loss"), (int, float))
                or not math.isfinite(metrics["loss"])
                or metrics["loss"] < 0
            ):
                raise ReadinessError(f"{split} loss is invalid.")
            macro = _mapping(metrics.get("macro"), f"{split}.macro")
            per_label = _mapping(metrics.get("per_label"), f"{split}.per_label")
            if set(per_label) != set(labels):
                raise ReadinessError(f"{split} per-label metrics are incomplete.")
            for metric_name in REQUIRED_METRICS:
                _metric(macro.get(metric_name), f"{split}.macro.{metric_name}")
            for label in labels:
                item = _mapping(per_label[label], f"{split}.{label}")
                for metric_name in REQUIRED_METRICS:
                    _metric(item.get(metric_name), f"{split}.{label}.{metric_name}")
                if item.get("threshold") != thresholds[label]:
                    raise ReadinessError(f"{split} threshold differs for {label}.")
                if item.get("threshold_source") != threshold_source:
                    raise ReadinessError(f"{split} threshold source differs for {label}.")
                if (
                    not isinstance(item.get("positive_support"), int)
                    or item["positive_support"] < 0
                    or not isinstance(item.get("negative_support"), int)
                    or item["negative_support"] < 0
                ):
                    raise ReadinessError(f"{split} support is invalid for {label}.")

        test_metrics = _mapping(
            _load_json(settings.bundle_dir / "test_metrics.json"),
            "test_metrics",
        )
        macro = test_metrics["macro"]
        return (
            f"Validation and one-time test metrics cover 14 labels; test macro "
            f"AUROC={macro['auroc']:.6f}, AUPRC={macro['auprc']:.6f}, "
            f"F1={macro['f1']:.6f}."
        )

    def _database(self) -> Database:
        settings = self._require_settings()
        return Database.create(settings.database_path)

    def _check_database_contract(self) -> str:
        database = self._database()
        tables = set(inspect(database.engine).get_table_names())
        missing = sorted(REQUIRED_TABLES - tables)
        if missing:
            raise ReadinessError(f"Demo database is missing tables: {missing}")
        models = (
            SyntheticPatient,
            ImagingStudy,
            ModelPrediction,
            PredictionFinding,
            ClinicianReview,
            ClinicalDraftRecord,
            ToolExecutionLog,
            ClinicianSummaryApproval,
            PatientMessage,
        )
        with database.session() as session:
            counts = {
                model.__tablename__: session.scalar(select(func.count()).select_from(model))
                for model in models
            }
            empty = sorted(name for name, count in counts.items() if not count)
            if empty:
                raise ReadinessError(f"Demo database has no records in: {empty}")
            invalid_patients = session.scalar(
                select(func.count())
                .select_from(SyntheticPatient)
                .where(SyntheticPatient.is_synthetic.is_not(True))
            )
            if invalid_patients:
                raise ReadinessError("Demo database contains a non-synthetic patient.")
            invalid_severity = session.scalar(
                select(func.count())
                .select_from(ClinicianReview)
                .where(ClinicianReview.severity_source != "manual_simulated_clinician")
            )
            if invalid_severity:
                raise ReadinessError("A review lacks manual severity provenance.")
        return (
            "All nine persistence tables contain records; patients are synthetic "
            "and clinician severity provenance is manual."
        )

    def _check_approval_gated_workflow(self) -> str:
        database = self._database()
        with database.session() as session:
            message = session.scalar(
                select(PatientMessage).order_by(
                    PatientMessage.created_at_utc.desc(),
                    PatientMessage.id.desc(),
                )
            )
            if message is None:
                raise ReadinessError("No completed patient message exists.")
            approval = session.get(ClinicianSummaryApproval, message.approval_id)
            if approval is None or approval.study_id != message.study_id:
                raise ReadinessError("Patient message approval provenance is invalid.")
            payload = PatientMessageDraft.model_validate(message.message_payload)
            if payload.summary != approval.approved_summary or payload.approved_next_steps != tuple(
                approval.approved_next_steps
            ):
                raise ReadinessError("Patient message differs from approved content.")
            draft = session.get(ClinicalDraftRecord, approval.draft_id)
            if draft is None:
                raise ReadinessError("Approval source draft is missing.")
            draft_payload = ClinicalDraft.model_validate(draft.draft_payload)
            prediction = session.get(ModelPrediction, draft.prediction_id)
            review = session.get(ClinicianReview, draft.clinician_review_id)
            study = session.get(ImagingStudy, draft.study_id)
            if prediction is None or review is None or study is None:
                raise ReadinessError("Draft source records are incomplete.")
            expected_sources = (
                study.patient_id,
                study.id,
                prediction.id,
                review.id,
            )
            if draft_payload.source_record_identifiers != expected_sources:
                raise ReadinessError("Draft source identifiers differ from persistence.")
            if tuple(review.reviewed_findings) != (draft_payload.potential_imaging_findings):
                raise ReadinessError("Draft findings differ from clinician review.")
            tool_count = session.scalar(
                select(func.count())
                .select_from(ToolExecutionLog)
                .where(ToolExecutionLog.draft_id == draft.id)
            )
            if tool_count != 3:
                raise ReadinessError("Draft does not have exactly three tool logs.")
            completed_study_id = study.id

        state = WorkflowService(database).workflow_state(completed_study_id)
        if state is not WorkflowState.PATIENT_MESSAGE_CREATED:
            raise ReadinessError(f"Completed study state is {state}.")
        self._completed_study_id = completed_study_id
        return (
            "A completed study preserves prediction, review, draft, approval, "
            "approved-only patient message, source IDs, and three tool logs."
        )

    def _check_cli_entrypoint(self) -> str:
        project_root = self.config_path.parent.parent
        cli_path = project_root / "scripts" / "cxr_cli.py"
        if not cli_path.is_file():
            raise ReadinessError(f"CLI entrypoint is missing: {cli_path}")
        source = cli_path.read_text(encoding="utf-8")
        required_fragments = (
            "SAFETY_NOTICE",
            '"llm-status"',
            '"patients"',
            '"demo"',
            '"predict"',
            '"review"',
            '"draft"',
            '"approve"',
            '"message"',
            '"history"',
            '"readiness"',
            "collect_runtime_secrets",
            "OpenRouterProvider",
            '"real_provider_connected"',
        )
        missing = [fragment for fragment in required_fragments if fragment not in source]
        if missing:
            raise ReadinessError(f"CLI entrypoint is missing workflow contracts: {missing}")
        return (
            "CLI entrypoint contains the safety notice, hidden runtime-secret "
            "bootstrap, real OpenRouter adapter, guided visual demo, and complete "
            "workflow commands."
        )
