from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError
from sqlalchemy import func, select
from torch import nn

from cxr_poc.database.models import (
    ClinicianReview,
    ImmutableRecordError,
    ModelPrediction,
    PredictionFinding,
    PredictionLocalization,
    SyntheticPatient,
)
from cxr_poc.database.repository import (
    Database,
    PersistenceError,
    create_imaging_study,
    load_study_history,
    record_clinician_review,
    record_model_prediction,
    seed_synthetic_patients,
)
from cxr_poc.database.schemas import (
    ClinicianReviewCreate,
    ReviewDecision,
    Severity,
)
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.model.finalize import BUNDLE_REQUIRED_FILES
from cxr_poc.model.inference import (
    BundleError,
    FindingPrediction,
    InferenceResult,
    LocalModelBundle,
)
from cxr_poc.model.localization import BoundingBoxCandidate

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


class TinyNetwork(nn.Module):
    def __init__(self, num_labels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.linspace(-1, 1, num_labels))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.bias.unsqueeze(0).expand(len(images), -1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fake_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir()
    thresholds = dict.fromkeys(LABELS, 0.5)
    manifest_sha256 = "a" * 64
    model = TinyNetwork(len(LABELS))
    torch.save(
        {
            "bundle_schema_version": 1,
            "architecture": "densenet121",
            "model_version": "tiny-test-v1",
            "model_state_dict": model.state_dict(),
            "labels": list(LABELS),
            "thresholds": thresholds,
            "manifest_sha256": manifest_sha256,
        },
        bundle_dir / "model.pt",
    )
    (bundle_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "architecture": "densenet121",
                    "image_size": 32,
                    "grayscale_to_rgb": True,
                    "freeze_backbone": False,
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "labels.json").write_text(
        json.dumps(LABELS) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "thresholds.json").write_text(
        json.dumps(thresholds) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "validation_metrics.json").write_text("{}\n", encoding="utf-8")
    (bundle_dir / "test_metrics.json").write_text("{}\n", encoding="utf-8")
    (bundle_dir / "environment.txt").write_text("test=true\n", encoding="utf-8")
    (bundle_dir / "training_manifest.json").write_text(
        json.dumps({"manifest_sha256": manifest_sha256}) + "\n",
        encoding="utf-8",
    )
    file_hashes = {filename: _sha256(bundle_dir / filename) for filename in BUNDLE_REQUIRED_FILES}
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "educational_only": True,
                "clinical_use": False,
                "model_version": "tiny-test-v1",
                "manifest_sha256": manifest_sha256,
                "required_files": list(BUNDLE_REQUIRED_FILES),
                "file_sha256": file_hashes,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _inference_result(image_path: Path) -> InferenceResult:
    input_sha256 = _sha256(image_path)
    findings = tuple(
        FindingPrediction(
            label_index=index,
            label=label,
            probability=0.75 if index < 2 else 0.25,
            threshold=0.5,
            predicted_positive=index < 2,
        )
        for index, label in enumerate(LABELS)
    )
    return InferenceResult(
        model_version="test-model-v1",
        bundle_manifest_sha256="b" * 64,
        training_manifest_sha256="a" * 64,
        input_path=str(image_path.resolve()),
        input_filename=image_path.name,
        input_sha256=input_sha256,
        device="cpu",
        created_at_utc=datetime.now(UTC),
        label_order=LABELS,
        findings=findings,
        localization_candidates=(
            BoundingBoxCandidate(
                label_index=0,
                label=LABELS[0],
                classification_probability=0.75,
                classification_threshold=0.5,
                x_min=0,
                y_min=0,
                x_max=8,
                y_max=8,
                image_width=16,
                image_height=16,
                heatmap_threshold=0.6,
                feature_map_width=7,
                feature_map_height=7,
            ),
        ),
    )


def test_bundle_loads_strictly_and_runs_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "bundle"
    _write_fake_bundle(bundle_dir)
    monkeypatch.setattr(
        "cxr_poc.model.inference.build_densenet121",
        lambda num_labels, **_kwargs: TinyNetwork(num_labels),
    )
    image_path = tmp_path / "image.png"
    Image.new("L", (40, 50), color=128).save(image_path)

    bundle = LocalModelBundle.load(bundle_dir, device="cpu")
    result = bundle.predict(image_path)

    assert result.model_version == "tiny-test-v1"
    assert result.device == "cpu"
    assert result.label_order == LABELS
    assert len(result.findings) == 14
    assert result.positive_labels == LABELS[7:]
    assert result.clinical_use is False
    assert result.educational_only is True


def test_bundle_rejects_a_tampered_required_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "bundle"
    _write_fake_bundle(bundle_dir)
    monkeypatch.setattr(
        "cxr_poc.model.inference.build_densenet121",
        lambda num_labels, **_kwargs: TinyNetwork(num_labels),
    )
    (bundle_dir / "labels.json").write_text("[]\n", encoding="utf-8")

    with pytest.raises(BundleError, match="checksum mismatch"):
        LocalModelBundle.load(bundle_dir, device="cpu")


def test_synthetic_prediction_and_review_are_persisted_append_only(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "study.png"
    Image.new("L", (16, 16), color=90).save(image_path)
    database = Database.create(tmp_path / "demo.sqlite3")
    database.initialize()
    generated = generate_synthetic_patients(3, seed=42)

    with database.session() as session, session.begin():
        patients = seed_synthetic_patients(session, generated)
        study = create_imaging_study(
            session,
            patient_key=patients[0].patient_key,
            image_path=image_path,
            view_position="PA",
        )
        prediction = record_model_prediction(
            session,
            study_id=study.id,
            result=_inference_result(image_path),
        )
        study_id = study.id
        prediction_id = prediction.id

    review_input = ClinicianReviewCreate(
        reviewer_id="SIM-CLINICIAN-001",
        decision=ReviewDecision.EDIT,
        reviewed_findings=(LABELS[0], LABELS[1], LABELS[2]),
        severity=Severity.MODERATE,
        notes="Synthetic manual review.",
    )
    with database.session() as session, session.begin():
        review = record_clinician_review(
            session,
            prediction_id=prediction_id,
            review=review_input,
        )
        review_id = review.id

    with database.session() as session:
        history = load_study_history(session, study_id)
        assert history.patient.is_synthetic is True
        assert history.association_notice.endswith("demonstration patient only.")
        assert len(history.predictions) == 1
        assert len(history.predictions[0].findings) == 14
        assert len(history.predictions[0].localizations) == 1
        assert history.predictions[0].localizations[0].validation_status == (
            "unvalidated_candidate"
        )
        assert history.predictions[0].bundle_manifest_sha256 == "b" * 64
        assert history.predictions[0].training_manifest_sha256 == "a" * 64
        assert history.predictions[0].model_input_sha256 == _sha256(image_path)
        assert not hasattr(history.predictions[0], "severity")
        assert {
            finding.label
            for finding in history.predictions[0].findings
            if finding.predicted_positive
        } == set(LABELS[:2])
        assert len(history.predictions[0].reviews) == 1
        assert history.predictions[0].reviews[0].id == review_id
        assert history.predictions[0].reviews[0].severity == "moderate"
        assert history.predictions[0].reviews[0].severity_source == "manual_simulated_clinician"
        assert session.scalar(select(func.count()).select_from(SyntheticPatient)) == 3
        assert session.scalar(select(func.count()).select_from(ModelPrediction)) == 1
        assert session.scalar(select(func.count()).select_from(PredictionFinding)) == 14
        assert session.scalar(select(func.count()).select_from(PredictionLocalization)) == 1
        assert session.scalar(select(func.count()).select_from(ClinicianReview)) == 1

    with database.session() as session:
        saved_prediction = session.get(ModelPrediction, prediction_id)
        assert saved_prediction is not None
        saved_prediction.model_version = "overwritten"
        with pytest.raises(ImmutableRecordError, match="append-only"):
            session.commit()
        session.rollback()

    with database.session() as session:
        saved_review = session.get(ClinicianReview, review_id)
        assert saved_review is not None
        saved_review.notes = "overwritten"
        with pytest.raises(ImmutableRecordError, match="append-only"):
            session.commit()
        session.rollback()


def test_review_decisions_fail_closed_and_severity_is_explicit(tmp_path: Path) -> None:
    image_path = tmp_path / "study.png"
    Image.new("L", (16, 16), color=90).save(image_path)
    database = Database.create(tmp_path / "demo.sqlite3")
    database.initialize()

    with database.session() as session, session.begin():
        patient = seed_synthetic_patients(
            session,
            generate_synthetic_patients(1, seed=9),
        )[0]
        study = create_imaging_study(
            session,
            patient_key=patient.patient_key,
            image_path=image_path,
            view_position="AP",
        )
        prediction = record_model_prediction(
            session,
            study_id=study.id,
            result=_inference_result(image_path),
        )
        prediction_id = prediction.id

    with database.session() as session:
        with pytest.raises(PersistenceError, match="accepted review"):
            record_clinician_review(
                session,
                prediction_id=prediction_id,
                review=ClinicianReviewCreate(
                    reviewer_id="SIM-CLINICIAN-001",
                    decision=ReviewDecision.ACCEPT,
                    reviewed_findings=(),
                    severity=Severity.NOT_ASSESSED,
                ),
            )
        with pytest.raises(PersistenceError, match="rejected review"):
            record_clinician_review(
                session,
                prediction_id=prediction_id,
                review=ClinicianReviewCreate(
                    reviewer_id="SIM-CLINICIAN-001",
                    decision=ReviewDecision.REJECT,
                    reviewed_findings=(LABELS[0],),
                    severity=Severity.MILD,
                ),
            )
        with pytest.raises(PersistenceError, match="edited review"):
            record_clinician_review(
                session,
                prediction_id=prediction_id,
                review=ClinicianReviewCreate(
                    reviewer_id="SIM-CLINICIAN-001",
                    decision=ReviewDecision.EDIT,
                    reviewed_findings=LABELS[:2],
                    severity=Severity.SEVERE,
                ),
            )

    with pytest.raises(ValidationError):
        ClinicianReviewCreate(
            reviewer_id="SIM-CLINICIAN-001",
            decision=ReviewDecision.ACCEPT,
            reviewed_findings=LABELS[:2],
            severity="0.99",
        )


def test_synthetic_generation_is_deterministic_and_non_identifying() -> None:
    first = generate_synthetic_patients(4, seed=123)
    second = generate_synthetic_patients(4, seed=123)

    assert first == second
    assert all(record.patient_key.startswith("SYN-") for record in first)
    assert all(record.display_name.startswith("Synthetic Patient ") for record in first)
    assert all(not hasattr(record, "email") for record in first)
