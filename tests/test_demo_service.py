from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_model_prediction,
)
from cxr_poc.database.schemas import ReviewDecision, Severity
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.llm.providers import DeterministicMockProvider
from cxr_poc.llm.schemas import WorkflowState
from cxr_poc.model.inference import FindingPrediction, InferenceResult
from cxr_poc.workflow.demo import DemoService, DemoServiceError
from cxr_poc.workflow.service import WorkflowError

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


def _result(image_path: Path, model_version: str = "snapshot-test-v1") -> InferenceResult:
    return InferenceResult(
        model_version=model_version,
        bundle_manifest_sha256="b" * 64,
        training_manifest_sha256="a" * 64,
        input_path=str(image_path.resolve()),
        input_filename=image_path.name,
        input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        device="cpu",
        created_at_utc=datetime.now(UTC),
        label_order=LABELS,
        findings=tuple(
            FindingPrediction(
                label_index=index,
                label=label,
                probability=0.75 if index < 2 else 0.1,
                threshold=0.5,
                predicted_positive=index < 2,
            )
            for index, label in enumerate(LABELS)
        ),
    )


def _service(tmp_path: Path) -> DemoService:
    service = DemoService(
        database=Database.create(tmp_path / "snapshot.sqlite3"),
        provider=DeterministicMockProvider(),
        prompt_version="clinical-draft-v1",
        max_agent_turns=3,
    )
    service.initialize(generate_synthetic_patients(3, seed=41))
    return service


def _predicted_study(service: DemoService, tmp_path: Path) -> str:
    image_path = tmp_path / "study.png"
    Image.new("L", (64, 64), color=90).save(image_path)
    patient = service.list_patients()[0]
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
            result=_result(image_path),
        )
        return study.id


def test_snapshot_lists_synthetic_patients_and_all_model_outputs(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    study_id = _predicted_study(service, tmp_path)
    patient = service.list_patients()[0]

    assert len(service.list_patients()) == 3
    assert patient.study_count == 1
    assert service.list_studies(patient.id)[0].id == study_id

    snapshot = service.get_study_workflow(study_id)
    assert snapshot.patient_key == patient.patient_key
    assert snapshot.workflow_state is WorkflowState.PREDICTED
    assert len(snapshot.prediction.findings) == 14
    assert snapshot.prediction.threshold_positive_labels == LABELS[:2]
    assert snapshot.review is None
    assert [event.event_type for event in snapshot.events] == ["prediction"]
    agent_context = service.workflow.get_case_context(study_id)
    assert agent_context.image_filename == "study.png"
    assert agent_context.view_position == "PA"
    assert agent_context.source_dataset == "NIH ChestX-ray14"
    assert "synthetic demonstration patient only" in (agent_context.image_association_notice)


def test_snapshot_enforces_complete_approval_gated_workflow(tmp_path: Path) -> None:
    service = _service(tmp_path)
    study_id = _predicted_study(service, tmp_path)

    with pytest.raises(WorkflowError, match="blocked until clinician summary approval"):
        service.generate_patient_message(study_id)
    with pytest.raises(DemoServiceError, match="clinician review is required"):
        service.generate_draft(study_id)

    review_id = service.record_review(
        study_id=study_id,
        reviewer_id="SIM-CLINICIAN-DEMO",
        decision=ReviewDecision.EDIT,
        reviewed_findings=(LABELS[1], LABELS[2]),
        severity=Severity.MODERATE,
        notes="Manual simulated-clinician review.",
    )
    reviewed = service.get_study_workflow(study_id)
    assert reviewed.review is not None
    assert reviewed.review.id == review_id
    assert reviewed.review.severity == "moderate"
    assert reviewed.review.severity_source == "manual_simulated_clinician"
    assert reviewed.workflow_state is WorkflowState.CLINICIAN_REVIEWED

    with pytest.raises(DemoServiceError, match="already has a clinician review"):
        service.record_review(
            study_id=study_id,
            reviewer_id="SIM-CLINICIAN-DEMO",
            decision="reject",
            reviewed_findings=(),
            severity="not_assessed",
            notes="Duplicate.",
        )

    draft_id = service.generate_draft(study_id)
    drafted = service.get_study_workflow(study_id)
    assert drafted.draft is not None
    assert drafted.draft.id == draft_id
    assert drafted.draft.payload.potential_imaging_findings == (LABELS[1], LABELS[2])
    assert "Simulated clinician-assigned severity: moderate." in (
        drafted.draft.payload.clinician_considerations
    )
    with pytest.raises(DemoServiceError, match="already has a saved draft"):
        service.generate_draft(study_id)

    approval_id = service.approve_draft(
        study_id=study_id,
        draft_id=draft_id,
        approver_id="SIM-CLINICIAN-DEMO",
        approved_summary="Edited educational summary for the demonstration.",
        approved_next_steps=("Discuss this approved summary with a qualified clinician.",),
    )
    approved = service.get_study_workflow(study_id)
    assert approved.approval is not None
    assert approved.approval.id == approval_id
    assert approved.approval.was_edited is True
    assert approved.workflow_state is WorkflowState.CLINICIAN_SUMMARY_APPROVED

    message_id = service.generate_patient_message(study_id)
    completed = service.get_study_workflow(study_id)
    assert completed.message is not None
    assert completed.message.id == message_id
    assert completed.message.payload.summary == approved.approval.approved_summary
    assert completed.workflow_state is WorkflowState.PATIENT_MESSAGE_CREATED
    assert [event.event_type for event in completed.events] == [
        "prediction",
        "clinician_review",
        "llm_draft",
        "clinician_approval",
        "patient_message",
    ]


def test_uploaded_inference_normalizes_image_and_persists_provenance(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    patient = service.list_patients()[1]
    buffer = BytesIO()
    Image.new("RGB", (48, 40), color=(20, 30, 40)).save(buffer, format="JPEG")

    class FakeBundle:
        def predict(self, image_path: str | Path) -> InferenceResult:
            resolved = Path(image_path)
            assert resolved.suffix == ".png"
            with Image.open(resolved) as normalized:
                assert normalized.mode == "L"
                assert normalized.size == (48, 40)
            return _result(resolved, model_version="fake-upload-v1")

    study_id, prediction_id = service.run_uploaded_inference(
        patient_id=patient.id,
        original_filename="uploaded-xray.jpg",
        image_bytes=buffer.getvalue(),
        view_position="AP",
        upload_dir=tmp_path / "uploads",
        bundle=FakeBundle(),
    )

    snapshot = service.get_study_workflow(study_id)
    assert snapshot.patient_id == patient.id
    assert snapshot.prediction.id == prediction_id
    assert snapshot.prediction.model_version == "fake-upload-v1"
    assert snapshot.view_position == "AP"
    assert snapshot.source_dataset == "User-provided local demo image"
    assert Path(snapshot.image_path).is_file()

    with pytest.raises(DemoServiceError, match="PNG or JPEG filename"):
        service.run_uploaded_inference(
            patient_id=patient.id,
            original_filename="../unsafe.png",
            image_bytes=buffer.getvalue(),
            view_position="PA",
            upload_dir=tmp_path / "uploads",
            bundle=FakeBundle(),
        )
    with pytest.raises(DemoServiceError, match="PNG or JPEG filename"):
        service.run_uploaded_inference(
            patient_id=patient.id,
            original_filename="..\\unsafe.png",
            image_bytes=buffer.getvalue(),
            view_position="PA",
            upload_dir=tmp_path / "uploads",
            bundle=FakeBundle(),
        )
    with pytest.raises(DemoServiceError, match="readable PNG or JPEG"):
        service.run_uploaded_inference(
            patient_id=patient.id,
            original_filename="not-image.png",
            image_bytes=b"not-an-image",
            view_position="PA",
            upload_dir=tmp_path / "uploads",
            bundle=FakeBundle(),
        )
