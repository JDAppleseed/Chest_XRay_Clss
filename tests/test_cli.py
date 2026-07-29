from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from PIL import Image

from cxr_poc.database.repository import (
    Database,
    create_imaging_study,
    record_model_prediction,
)
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.llm.providers import (
    DeterministicMockProvider,
    OpenRouterConnection,
    ProviderResponseError,
)
from cxr_poc.llm.research_chat import PROFESSIONAL_OPERATOR_ASSERTION
from cxr_poc.llm.schemas import WorkflowState
from cxr_poc.model.inference import FindingPrediction, InferenceResult
from cxr_poc.model.localization import BoundingBoxCandidate
from cxr_poc.workflow.demo import DemoService
from scripts.cxr_cli import main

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


def test_direct_cli_source_checkout_bootstraps_src_layout(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "cxr_cli.py"

    result = subprocess.run(
        [sys.executable, "-I", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Command-line interface for the complete educational chest X-ray workflow." in (
        result.stdout
    )


def _result(image_path: Path, model_version: str = "cli-test-v1") -> InferenceResult:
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
                probability=0.7 if index < 2 else 0.15,
                threshold=0.5,
                predicted_positive=index < 2,
            )
            for index, label in enumerate(LABELS)
        ),
        localization_candidates=(
            BoundingBoxCandidate(
                label_index=0,
                label="Atelectasis",
                classification_probability=0.7,
                classification_threshold=0.5,
                x_min=8,
                y_min=8,
                x_max=56,
                y_max=56,
                image_width=64,
                image_height=64,
                heatmap_threshold=0.6,
                feature_map_width=7,
                feature_map_height=7,
            ),
        ),
    )


def _configured_predicted_study(tmp_path: Path) -> tuple[Path, DemoService, str]:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "local_demo.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "project": {
                    "name": "chest-xray-cds-poc",
                    "profile": "cli_test",
                    "educational_only": True,
                },
                "paths": {
                    "bundle_dir": "artifacts/model_bundle",
                    "database_path": "artifacts/cli-test.sqlite3",
                },
                "synthetic": {"seed": 73, "patient_count": 1},
                "inference": {"device": "cpu"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    database_path = tmp_path / "artifacts" / "cli-test.sqlite3"
    service = DemoService(
        database=Database.create(database_path),
        provider=DeterministicMockProvider(),
        prompt_version="clinical-draft-v1",
        max_agent_turns=3,
    )
    service.initialize(generate_synthetic_patients(1, seed=73))
    patient = service.list_patients()[0]
    image_path = tmp_path / "artifacts" / "study.png"
    Image.new("L", (64, 64), color=100).save(image_path)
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
        study_id = study.id
    return config_path, service, study_id


def _run(capsys, *arguments: str) -> dict:
    assert main(arguments) == 0
    return json.loads(capsys.readouterr().out)


def test_consolidated_cli_runs_complete_approval_gated_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, service, study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "false")
    base = ("--config", str(config_path))

    status = _run(capsys, *base, "llm-status")
    assert status["deterministic_mock_active"] is True
    assert status["real_provider_adapter_available"] is True
    assert status["real_provider_connected"] is False
    assert status["network_request_performed"] is False

    patients = _run(capsys, *base, "patients")
    assert len(patients["patients"]) == 1
    patient_key = patients["patients"][0]["patient_key"]
    studies = _run(capsys, *base, "studies", "--patient-key", patient_key)
    assert studies["studies"][0]["id"] == study_id

    with pytest.raises(SystemExit) as blocked:
        main((*base, "message", "--study-id", study_id))
    assert blocked.value.code == 2
    assert "blocked until clinician summary approval" in capsys.readouterr().err

    reviewed = _run(
        capsys,
        *base,
        "review",
        "--study-id",
        study_id,
        "--decision",
        "edit",
        "--finding",
        "Cardiomegaly",
        "--finding",
        "Effusion",
        "--severity",
        "moderate",
        "--notes",
        "Manual CLI review.",
    )
    assert reviewed["workflow"]["review"]["reviewed_findings"] == [
        "Cardiomegaly",
        "Effusion",
    ]
    assert reviewed["workflow"]["review"]["severity"] == "moderate"
    assert reviewed["workflow"]["review"]["severity_source"] == ("manual_simulated_clinician")

    drafted = _run(capsys, *base, "draft", "--study-id", study_id)
    assert drafted["workflow"]["draft"]["payload"]["potential_imaging_findings"] == [
        "Cardiomegaly",
        "Effusion",
    ]

    approved = _run(
        capsys,
        *base,
        "approve",
        "--study-id",
        study_id,
        "--summary",
        "Edited educational summary approved through the CLI.",
        "--next-step",
        "Discuss the approved summary with a qualified clinician.",
    )
    assert approved["workflow"]["approval"]["was_edited"] is True
    assert approved["workflow"]["workflow_state"] == (WorkflowState.CLINICIAN_SUMMARY_APPROVED)

    messaged = _run(capsys, *base, "message", "--study-id", study_id)
    assert (
        messaged["workflow"]["message"]["payload"]["summary"]
        == (approved["workflow"]["approval"]["approved_summary"])
    )
    assert messaged["workflow"]["workflow_state"] == (WorkflowState.PATIENT_MESSAGE_CREATED)

    history = _run(capsys, *base, "history", "--study-id", study_id)
    assert [event["event_type"] for event in history["events"]] == [
        "prediction",
        "clinician_review",
        "llm_draft",
        "clinician_approval",
        "patient_message",
    ]
    shown = _run(capsys, *base, "show", "--study-id", study_id)
    assert len(shown["workflow"]["prediction"]["findings"]) == 14
    assert service.get_study_workflow(study_id).workflow_state is (
        WorkflowState.PATIENT_MESSAGE_CREATED
    )


def test_professional_chat_cli_cannot_change_workflow_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, service, study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    snapshot = service.get_study_workflow(study_id)
    service.record_review(
        study_id=study_id,
        reviewer_id="SIM-CLINICIAN-RESEARCH",
        decision="accept",
        reviewed_findings=snapshot.prediction.threshold_positive_labels,
        severity="not_assessed",
        notes="Synthetic professional research test.",
    )
    service.generate_draft(study_id)
    before = service.get_study_workflow(study_id)
    before_events = tuple((event.event_type, event.record_id) for event in before.events)
    responses = iter(("What is recorded and what remains unknown?", "done"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

    assert (
        main(
            (
                "--config",
                str(config_path),
                "professional-chat",
                "--study-id",
                study_id,
                "--operator-assertion",
                PROFESSIONAL_OPERATOR_ASSERTION,
            )
        )
        == 0
    )

    after = service.get_study_workflow(study_id)
    assert tuple((event.event_type, event.record_id) for event in after.events) == before_events
    assert after.approval is None
    assert after.message is None
    output = capsys.readouterr().out
    assert "workflow_records_written" in output
    assert '"workflow_records_written": 0' in output
    assert "Ephemeral transcript discarded" in output


def test_llm_status_prompts_for_key_and_confirms_real_openrouter_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _service, _study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key-must-be-ignored")
    monkeypatch.setenv("LLM_MODEL", "example/configured-model")
    prompted: list[str] = []
    prompted_key = "getpass-runtime-test-key"
    monkeypatch.setattr(
        "getpass.getpass",
        lambda message: prompted.append(message) or prompted_key,
    )

    class FakeOpenRouterProvider:
        def __init__(self, settings) -> None:
            assert settings.openrouter_api_key is not None
            assert settings.openrouter_api_key.get_secret_value() == prompted_key

        @staticmethod
        def check_connection() -> OpenRouterConnection:
            return OpenRouterConnection(
                model="example/configured-model",
                endpoint="https://openrouter.ai/api/v1",
            )

    monkeypatch.setattr(
        "scripts.cxr_cli.OpenRouterProvider",
        FakeOpenRouterProvider,
    )

    status = _run(capsys, "--config", str(config_path), "llm-status")

    assert prompted == ["OpenRouter API key (hidden, process memory only): "]
    assert status["configured_provider"] == "openrouter"
    assert status["provider_model"] == "example/configured-model"
    assert status["deterministic_mock_active"] is False
    assert status["real_provider_adapter_available"] is True
    assert status["real_provider_connected"] is True
    assert status["credential_source"] == "getpass"
    assert status["model_capabilities_verified"] is True
    assert status["network_request_performed"] is True
    assert status["billable_model_request_performed"] is False
    serialized = json.dumps(status)
    assert prompted_key not in serialized
    assert "environment-key-must-be-ignored" not in serialized


def test_cli_empty_getpass_secret_stops_before_service_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _service_instance, _study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setattr("getpass.getpass", lambda _message: "")
    monkeypatch.setattr(
        "scripts.cxr_cli._service",
        lambda *_args, **_kwargs: pytest.fail("Service must not initialize without a key."),
    )

    with pytest.raises(SystemExit) as stopped:
        main(("--config", str(config_path), "patients"))

    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "hidden startup prompt" in error
    assert "OPENROUTER_API_KEY" not in error


def test_cli_displays_unvalidated_llm_response_without_persisting_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _service_instance, study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    raw_response = '{"draft":"unvalidated synthetic response"}'

    def failed_draft(_service: DemoService, _study_id: str) -> str:
        raise ProviderResponseError(
            "Structured validation failed.",
            display_content=raw_response,
        )

    monkeypatch.setattr(DemoService, "generate_draft", failed_draft)

    with pytest.raises(SystemExit) as stopped:
        main(("--config", str(config_path), "draft", "--study-id", study_id))

    captured = capsys.readouterr()
    assert stopped.value.code == 2
    assert "Unvalidated LLM response displayed for clinician review" in captured.out
    assert raw_response in captured.out
    assert "not persisted" in captured.out
    assert raw_response not in captured.err


def test_cli_predict_normalizes_and_persists_new_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, service, _study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    patient_key = service.list_patients()[0].patient_key
    upload = tmp_path / "new-xray.jpg"
    Image.new("RGB", (48, 40), color=(20, 30, 40)).save(upload)

    class FakeBundle:
        def predict(self, image_path: str | Path) -> InferenceResult:
            normalized = Path(image_path)
            with Image.open(normalized) as image:
                assert image.mode == "L"
            return _result(normalized, model_version="cli-upload-v1")

    monkeypatch.setattr(
        "scripts.cxr_cli.LocalModelBundle.load",
        lambda *_args, **_kwargs: FakeBundle(),
    )
    output = _run(
        capsys,
        "--config",
        str(config_path),
        "predict",
        "--patient-key",
        patient_key,
        "--image",
        str(upload),
        "--view-position",
        "AP",
        "--device",
        "cpu",
    )

    assert output["workflow"]["prediction"]["model_version"] == "cli-upload-v1"
    assert output["workflow"]["view_position"] == "AP"
    assert output["workflow"]["source_dataset"] == "User-provided local demo image"
    assert len(output["workflow"]["prediction"]["findings"]) == 14


def test_guided_demo_presents_image_and_completes_human_approved_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, service, _study_id = _configured_predicted_study(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    patient_key = service.list_patients()[0].patient_key
    image_dir = tmp_path / "data" / "raw" / "images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "guided-demo.png"
    Image.new("L", (64, 64), color=85).save(image_path)
    manifest_path = tmp_path / "data" / "manifests" / "split_manifest_v1.csv"
    manifest_path.parent.mkdir(parents=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "manifest_version",
                "split",
                "patient_id",
                "image_filename",
                "view_position",
                "finding_labels",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "manifest_version": "1",
                "split": "train",
                "patient_id": "100",
                "image_filename": image_path.name,
                "view_position": "PA",
                "finding_labels": "Pneumonia",
            }
        )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["demo_images"] = {
        "manifest_path": "data/manifests/split_manifest_v1.csv",
        "image_dir": "data/raw/images",
        "source_dataset": "NIH ChestX-ray14 guided test catalog",
        "terminal_preview_width": 24,
    }
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    class FakeBundle:
        def predict(self, normalized_path: str | Path) -> InferenceResult:
            return _result(Path(normalized_path), model_version="guided-demo-v1")

    monkeypatch.setattr(
        "scripts.cxr_cli.LocalModelBundle.load",
        lambda *_args, **_kwargs: FakeBundle(),
    )
    presented: list[Path] = []

    def fake_present(path: Path, *, launch_viewer: bool) -> bool:
        assert launch_viewer is True
        presented.append(path)
        return True

    monkeypatch.setattr("scripts.cxr_cli._present_image", fake_present)
    responses = iter(
        (
            "edit",
            "Effusion",
            "moderate",
            "Human reviewed the classifier result.",
            "What possible care pathways could be considered?",
            "done",
            "yes",
            "Human-edited educational summary.",
            "Discuss this approved educational summary with a qualified clinician.",
        )
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

    assert (
        main(
            (
                "--config",
                str(config_path),
                "demo",
                "--patient-key",
                patient_key,
                "--device",
                "cpu",
                "--professional-research-chat",
            )
        )
        == 0
    )

    output = capsys.readouterr().out
    assert len(presented) == 2
    assert presented[0] == image_path.resolve()
    assert presented[1].name.endswith("_cam_candidates.png")
    assert presented[1].is_file()
    assert "SUBJECT + X-RAY CONTEXT" in output
    assert "TERMINAL X-RAY PREVIEW" in output
    assert "Reference labels  : withheld from the interactive workflow" in output
    assert "NIH ChestX-ray14 guided test catalog" in output
    assert "Classifier output — unconfirmed model scores, not diagnoses" in output
    assert "Derived red-box overlay" in output
    assert "not lesion detections" in output
    assert "persisted synthetic patient context, immutable classifier record" in output
    assert "Structured LLM clinician decision-support draft" in output
    assert "LLM decision trace (high-level; not hidden chain-of-thought)" in output
    assert "PROFESSIONAL RESEARCH CHAT" in output
    assert "Operator assertion accepted" in output
    assert "Ephemeral transcript discarded" in output
    assert "Possible care pathways for discussion" in output
    assert "Final approved patient-friendly message" in output
    assert "Human-edited educational summary." in output
    assert "explicit offline mock mode" in output

    completed = [
        service.get_study_workflow(study.id)
        for study in service.list_studies(service.list_patients()[0].id)
        if service.get_study_workflow(study.id).prediction.model_version == "guided-demo-v1"
    ]
    assert len(completed) == 1
    assert completed[0].workflow_state is WorkflowState.PATIENT_MESSAGE_CREATED
    assert completed[0].review is not None
    assert completed[0].review.reviewed_findings == ("Effusion",)
    assert completed[0].review.severity == "moderate"
    assert completed[0].image_filename == "guided-demo.png"
    assert completed[0].source_dataset == "NIH ChestX-ray14 guided test catalog"
    assert completed[0].message is not None
    assert completed[0].message.payload.summary == "Human-edited educational summary."
