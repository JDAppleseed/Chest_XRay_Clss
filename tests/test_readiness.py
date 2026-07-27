from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_model_prediction,
)
from cxr_poc.database.schemas import ReviewDecision, Severity
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.llm.providers import DeterministicMockProvider
from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES
from cxr_poc.model.inference import FindingPrediction, InferenceResult
from cxr_poc.readiness import DemoReadinessAuditor
from cxr_poc.workflow.demo import DemoService

LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _metrics(split: str, threshold_source: str) -> dict:
    per_label = {
        label: {
            "auroc": 0.8,
            "auprc": 0.3,
            "precision": 0.4,
            "recall": 0.5,
            "f1": 0.44,
            "positive_support": 10,
            "negative_support": 90,
            "threshold": 0.5,
            "threshold_source": threshold_source,
        }
        for label in LABELS
    }
    return {
        "split": split,
        "image_count": 100,
        "loss": 0.2,
        "macro": {
            "auroc": 0.8,
            "auprc": 0.3,
            "precision": 0.4,
            "recall": 0.5,
            "f1": 0.44,
        },
        "per_label": per_label,
    }


def _write_bundle(bundle_dir: Path) -> tuple[str, str]:
    bundle_dir.mkdir(parents=True)
    manifest_sha256 = "a" * 64
    thresholds = dict.fromkeys(LABELS, 0.5)
    (bundle_dir / "model.pt").write_bytes(b"fake-state-for-injected-loader")
    (bundle_dir / "config.yaml").write_text(
        yaml.safe_dump({"model": {"architecture": "densenet121"}}),
        encoding="utf-8",
    )
    _write_json(bundle_dir / "labels.json", list(LABELS))
    _write_json(bundle_dir / "thresholds.json", thresholds)
    _write_json(
        bundle_dir / "validation_metrics.json",
        _metrics("validation", "validation_max_f1"),
    )
    test_metrics = _metrics("test", "validation_frozen")
    test_metrics["manifest_sha256"] = manifest_sha256
    _write_json(bundle_dir / "test_metrics.json", test_metrics)
    (bundle_dir / "environment.txt").write_text("test=true\n", encoding="utf-8")
    _write_json(
        bundle_dir / "training_manifest.json",
        {
            "manifest_sha256": manifest_sha256,
            "label_order": list(LABELS),
            "training_phase_test_split_evaluated": False,
            "final_test_evaluated_after_threshold_freeze": True,
            "split_summary": {
                "train": {"image_count": 200, "patient_count": 20},
                "validation": {"image_count": 100, "patient_count": 10},
                "test": {
                    "image_count": 100,
                    "patient_count": 10,
                    "label_statistics_withheld": True,
                },
            },
        },
    )
    hashes = {filename: _sha256(bundle_dir / filename) for filename in BUNDLE_REQUIRED_FILES}
    _write_json(
        bundle_dir / "bundle_manifest.json",
        {
            "schema_version": 1,
            "educational_only": True,
            "clinical_use": False,
            "test_evaluated_after_threshold_freeze": True,
            "required_files": list(BUNDLE_REQUIRED_FILES),
            "file_sha256": hashes,
            "manifest_sha256": manifest_sha256,
            "model_version": "readiness-test-v1",
        },
    )
    return _sha256(bundle_dir / "bundle_manifest.json"), manifest_sha256


def _inference(image_path: Path) -> InferenceResult:
    return InferenceResult(
        model_version="readiness-test-v1",
        bundle_manifest_sha256="b" * 64,
        training_manifest_sha256="a" * 64,
        input_path=str(image_path.resolve()),
        input_filename=image_path.name,
        input_sha256=_sha256(image_path),
        device="cpu",
        created_at_utc=datetime.now(UTC),
        label_order=LABELS,
        findings=tuple(
            FindingPrediction(
                label_index=index,
                label=label,
                probability=0.7 if index == 0 else 0.2,
                threshold=0.5,
                predicted_positive=index == 0,
            )
            for index, label in enumerate(LABELS)
        ),
    )


def _fixture(tmp_path: Path, *, complete: bool = True):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    artifacts = tmp_path / "artifacts"
    bundle_dir = artifacts / "model_bundle"
    bundle_hash, manifest_hash = _write_bundle(bundle_dir)
    config_path = config_dir / "local_demo.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "project": {"educational_only": True},
                "paths": {
                    "bundle_dir": "artifacts/model_bundle",
                    "database_path": "artifacts/demo.sqlite3",
                },
                "synthetic": {"seed": 11, "patient_count": 1},
                "inference": {"device": "cpu"},
            }
        ),
        encoding="utf-8",
    )
    cli_path = tmp_path / "scripts" / "cxr_cli.py"
    cli_path.parent.mkdir(parents=True)
    cli_path.write_text(
        "\n".join(
            (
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
        ),
        encoding="utf-8",
    )

    service = DemoService(
        database=Database.create(artifacts / "demo.sqlite3"),
        provider=DeterministicMockProvider(),
        prompt_version="clinical-draft-v1",
        max_agent_turns=3,
    )
    service.initialize(generate_synthetic_patients(1, seed=11))
    patient = service.list_patients()[0]
    image_path = artifacts / "study.png"
    Image.new("L", (64, 64), color=120).save(image_path)
    with service.database.session() as session, session.begin():
        study = create_imaging_study(
            session,
            patient_key=patient.patient_key,
            image_path=image_path,
            view_position="PA",
        )
        record_model_prediction(
            session,
            study_id=study.id,
            result=_inference(image_path),
        )
        study_id = study.id
    if complete:
        service.record_review(
            study_id=study_id,
            reviewer_id="SIM-CLINICIAN-READINESS",
            decision=ReviewDecision.ACCEPT,
            reviewed_findings=(LABELS[0],),
            severity=Severity.MILD,
            notes="Manual readiness review.",
        )
        draft_id = service.generate_draft(study_id)
        service.approve_draft(
            study_id=study_id,
            draft_id=draft_id,
            approver_id="SIM-CLINICIAN-READINESS",
            approved_summary="Approved educational readiness summary.",
            approved_next_steps=("Discuss this summary with a qualified clinician.",),
        )
        service.generate_patient_message(study_id)

    def fake_loader(_path: Path):
        return SimpleNamespace(
            labels=LABELS,
            thresholds=dict.fromkeys(LABELS, 0.5),
            model_version="readiness-test-v1",
            bundle_manifest_sha256=bundle_hash,
        )

    return config_path, bundle_dir, manifest_hash, fake_loader


def test_readiness_audit_passes_complete_safe_demo(tmp_path: Path) -> None:
    config_path, _bundle_dir, manifest_hash, fake_loader = _fixture(tmp_path)

    report = DemoReadinessAuditor(
        config_path,
        bundle_loader=fake_loader,
    ).audit()

    assert report.ready is True
    assert report.training_manifest_sha256 == manifest_hash
    assert report.completed_study_id is not None
    assert len(report.checks) == 7
    assert all(check.status == "pass" for check in report.checks)
    assert report.educational_only is True
    assert report.clinical_use is False


def test_readiness_audit_fails_tampered_bundle_and_incomplete_workflow(
    tmp_path: Path,
) -> None:
    config_path, bundle_dir, _manifest_hash, fake_loader = _fixture(
        tmp_path,
        complete=False,
    )
    (bundle_dir / "model.pt").write_bytes(b"tampered")

    report = DemoReadinessAuditor(
        config_path,
        bundle_loader=fake_loader,
    ).audit()
    checks = {check.name: check for check in report.checks}

    assert report.ready is False
    assert checks["bundle_integrity"].status == "fail"
    assert "checksum mismatch" in checks["bundle_integrity"].details
    assert checks["database_contract"].status == "fail"
    assert checks["approval_gated_workflow"].status == "fail"
