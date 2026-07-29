"""Command-line interface for the complete educational chest X-ray workflow."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Permit the documented `python scripts/cxr_cli.py ...` invocation directly from
# a source checkout, even when an editable-install path file is unavailable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from cxr_poc import SAFETY_NOTICE
from cxr_poc.database.repository import Database, PersistenceError
from cxr_poc.database.schemas import ReviewDecision, Severity
from cxr_poc.database.settings import (
    LocalDemoSettings,
    LocalDemoSettingsError,
    load_local_demo_settings,
)
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.demo_images import (
    DemoImageAssignment,
    DemoImageCatalogError,
    assign_local_demo_image,
    render_localization_overlay,
    render_terminal_xray,
)
from cxr_poc.llm.agent import AgentError
from cxr_poc.llm.providers import (
    DeterministicMockProvider,
    LLMProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
    ProviderResponseError,
)
from cxr_poc.llm.research_chat import (
    PROFESSIONAL_OPERATOR_ASSERTION,
    PROFESSIONAL_RESEARCH_BANNER,
    ProfessionalResearchChatError,
    ProfessionalResearchChatProvider,
    ProfessionalResearchChatSession,
    ProfessionalResearchContext,
)
from cxr_poc.llm.schemas import content_warnings
from cxr_poc.llm.settings import LLMSettings
from cxr_poc.llm.tools import ToolError
from cxr_poc.model.detection_artifacts import (
    DetectionArtifacts,
    create_supervised_detection_artifacts,
)
from cxr_poc.model.inference import BundleError, LocalModelBundle
from cxr_poc.readiness import DemoReadinessAuditor
from cxr_poc.runtime_secrets import (
    RuntimeSecretError,
    collect_runtime_secrets,
)
from cxr_poc.workflow.demo import (
    DemoService,
    DemoServiceError,
    PatientListItem,
    StudyWorkflowSnapshot,
)
from cxr_poc.workflow.service import WorkflowError

CLI_ERRORS = (
    AgentError,
    BundleError,
    DemoServiceError,
    DemoImageCatalogError,
    LocalDemoSettingsError,
    OSError,
    PersistenceError,
    ProviderError,
    RuntimeSecretError,
    SQLAlchemyError,
    ToolError,
    ValidationError,
    ValueError,
    WorkflowError,
    ProfessionalResearchChatError,
)


def _add_optional_detector_arguments(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--detector-checkpoint",
        type=Path,
        help=(
            "Explicitly run the separate supervised RetinaNet research detector "
            "from this checksummed checkpoint."
        ),
    )
    subparser.add_argument(
        "--detector-score-threshold",
        type=float,
        default=None,
        help="Score threshold for optional supervised detector boxes (default: 0.25).",
    )
    subparser.add_argument(
        "--detector-device",
        choices=("auto", "cpu", "mps", "cuda"),
        help="Optional detector device; defaults to --device or local-demo inference device.",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/local_demo.yaml"),
        help="Educational local-demo YAML configuration.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("llm-status", help="Show the configured LLM connection status.")
    subparsers.add_parser("patients", help="List deterministic synthetic patients.")

    demo = subparsers.add_parser(
        "demo",
        help="Run the guided visual classifier-to-approved-message demonstration.",
    )
    demo.add_argument(
        "--patient-key",
        help="Preselect a synthetic subject; otherwise the CLI prompts for one.",
    )
    demo.add_argument(
        "--image",
        type=Path,
        help=(
            "Override the subject-linked local X-ray with a PNG/JPEG path. "
            "Without this option, subject selection assigns an image automatically."
        ),
    )
    demo.add_argument("--view-position", choices=("PA", "AP"))
    demo.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    _add_optional_detector_arguments(demo)
    demo.add_argument(
        "--no-open-image",
        action="store_true",
        help=(
            "Do not launch the operating-system viewer. The terminal preview is "
            "still always rendered."
        ),
    )
    demo.add_argument("--reviewer-id", default="SIM-CLINICIAN-CLI")
    demo.add_argument("--approver-id", default="SIM-CLINICIAN-CLI")
    demo.add_argument(
        "--professional-research-chat",
        action="store_true",
        help=(
            "Assert professional synthetic-research use and enable the isolated, "
            "ephemeral local chat after draft generation."
        ),
    )
    demo.add_argument(
        "--export-research-chat",
        action="store_true",
        help=(
            "Explicitly export professional-chat turns under ignored artifacts; "
            "requires --professional-research-chat."
        ),
    )

    studies = subparsers.add_parser("studies", help="List studies for a synthetic patient.")
    patient_selector = studies.add_mutually_exclusive_group(required=True)
    patient_selector.add_argument("--patient-key")
    patient_selector.add_argument("--patient-id")

    predict = subparsers.add_parser(
        "predict",
        help="Run verified local inference and save a new synthetic-patient study.",
    )
    predict.add_argument("--patient-key", required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--view-position", choices=("PA", "AP"), required=True)
    predict.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    _add_optional_detector_arguments(predict)

    for command, help_text in (
        ("show", "Show the complete current study workflow as JSON."),
        ("history", "Show append-only workflow history for a study."),
        ("state", "Show the current persisted workflow state."),
        ("draft", "Generate the structured clinician draft through the configured LLM."),
        ("message", "Generate an approval-sourced patient-friendly message."),
    ):
        subparser = subparsers.add_parser(command, help=help_text)
        subparser.add_argument("--study-id", required=True)

    professional_chat = subparsers.add_parser(
        "professional-chat",
        help="Run isolated, ephemeral local research chat for an existing structured draft.",
    )
    professional_chat.add_argument("--study-id", required=True)
    professional_chat.add_argument(
        "--operator-assertion",
        required=True,
        choices=(PROFESSIONAL_OPERATOR_ASSERTION,),
        help="Required exact assertion token for professional synthetic-research use.",
    )
    professional_chat.add_argument(
        "--export-transcript",
        action="store_true",
        help="Explicitly export the otherwise ephemeral transcript under ignored artifacts.",
    )

    review = subparsers.add_parser(
        "review",
        help="Save one simulated-clinician review with manual severity.",
    )
    review.add_argument("--study-id", required=True)
    review.add_argument(
        "--decision",
        choices=tuple(item.value for item in ReviewDecision),
        required=True,
    )
    review.add_argument(
        "--finding",
        action="append",
        default=[],
        help="Finding retained for an edit decision; repeat for multiple labels.",
    )
    review.add_argument(
        "--severity",
        choices=tuple(item.value for item in Severity),
        required=True,
        help="Manual entry only; never inferred from probability.",
    )
    review.add_argument("--reviewer-id", default="SIM-CLINICIAN-CLI")
    review.add_argument("--notes", default="")

    approve = subparsers.add_parser(
        "approve",
        help="Approve or edit the current structured draft.",
    )
    approve.add_argument("--study-id", required=True)
    approve.add_argument("--draft-id")
    approve.add_argument("--approver-id", default="SIM-CLINICIAN-CLI")
    approve.add_argument("--summary", required=True)
    approve.add_argument("--next-step", action="append", required=True)

    readiness = subparsers.add_parser(
        "readiness",
        help="Run the final read-only demo readiness audit.",
    )
    readiness.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    readiness.add_argument("--output", type=Path)
    return parser


def _print(payload: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "safety_notice": SAFETY_NOTICE,
                "educational_only": True,
                "clinical_use": False,
                **payload,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _service(
    settings: LocalDemoSettings,
    llm_settings: LLMSettings,
    provider: LLMProvider,
) -> DemoService:
    service = DemoService(
        database=Database.create(settings.database_path),
        provider=provider,
        prompt_version=llm_settings.prompt_version,
        max_agent_turns=llm_settings.max_agent_turns,
    )
    service.initialize(
        generate_synthetic_patients(
            settings.patient_count,
            seed=settings.synthetic_seed,
        )
    )
    return service


def _load_provider() -> tuple[LLMSettings, LLMProvider, dict[str, Any]]:
    provider_name = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    runtime_secrets = collect_runtime_secrets(llm_provider=provider_name)
    llm_settings = LLMSettings.from_environment(
        openrouter_api_key=runtime_secrets.openrouter_api_key,
        provider_default="ollama",
    )
    if llm_settings.provider == "mock":
        provider: LLMProvider = DeterministicMockProvider(llm_settings.mock_model)
        status = {
            "configured_provider": "mock",
            "provider_model": llm_settings.mock_model,
            "deterministic_mock_active": True,
            "real_provider_adapter_available": True,
            "real_provider_connected": False,
            "credential_source": "not_required",
            "model_capabilities_verified": False,
            "local_request_performed": False,
            "network_request_performed": False,
            "billable_model_request_performed": False,
        }
        return llm_settings, provider, status

    if llm_settings.provider == "ollama":
        configured_provider: LLMProvider = OllamaProvider(llm_settings)
    else:
        configured_provider = OpenRouterProvider(llm_settings)
    set_progress_callback = getattr(configured_provider, "set_progress_callback", None)
    if callable(set_progress_callback):
        set_progress_callback(lambda message: print(f"  ↳ LLM progress: {message}"))
    connection = configured_provider.check_connection()
    is_local = connection.provider == "ollama"
    status = {
        "configured_provider": connection.provider,
        "provider_model": connection.model,
        "deterministic_mock_active": False,
        "real_provider_adapter_available": True,
        "real_provider_connected": connection.connected,
        "credential_source": connection.credential_source,
        "endpoint": connection.endpoint,
        "model_capabilities_verified": connection.model_capabilities_verified,
        "local_request_performed": is_local,
        "network_request_performed": not is_local,
        "billable_model_request_performed": False,
    }
    return llm_settings, configured_provider, status


def _patient_id(
    service: DemoService,
    *,
    patient_key: str | None,
    patient_id: str | None = None,
) -> str:
    patients = service.list_patients()
    for patient in patients:
        if patient_key is not None and patient.patient_key == patient_key:
            return patient.id
        if patient_id is not None and patient.id == patient_id:
            return patient.id
    requested = patient_key or patient_id
    raise DemoServiceError(f"Synthetic patient does not exist: {requested}")


def _workflow_payload(snapshot: StudyWorkflowSnapshot) -> dict[str, Any]:
    return snapshot.model_dump(mode="json")


def _prompt_choice(
    prompt: str,
    choices: tuple[str, ...],
    *,
    default: str | None = None,
) -> str:
    rendered_choices = "/".join(choices)
    default_hint = f", default {default}" if default is not None else ""
    while True:
        value = input(f"{prompt} [{rendered_choices}{default_hint}]: ").strip()
        if not value and default is not None:
            return default
        normalized = value.lower()
        if normalized in choices:
            return normalized
        print(f"Choose one of: {', '.join(choices)}.")


def _prompt_patient(service: DemoService, patient_key: str | None) -> PatientListItem:
    patients = service.list_patients()
    if patient_key is not None:
        for patient in patients:
            if patient.patient_key == patient_key:
                return patient
        raise DemoServiceError(f"Synthetic patient does not exist: {patient_key}")

    print("\nSynthetic subjects")
    for index, patient in enumerate(patients, start=1):
        print(
            f"  {index}. {patient.display_name} ({patient.patient_key}) — "
            f"age {patient.age_years}, sex {patient.sex}, saved studies {patient.study_count}"
        )
    while True:
        selected = input(f"Select a synthetic subject [1-{len(patients)}]: ").strip()
        try:
            index = int(selected)
        except ValueError:
            index = 0
        if 1 <= index <= len(patients):
            return patients[index - 1]
        print("Enter one of the listed subject numbers.")


def _resolve_demo_image(
    image: Path | None,
    *,
    patient: PatientListItem,
    settings: LocalDemoSettings,
) -> tuple[Path, DemoImageAssignment | None]:
    if image is None:
        assignment = assign_local_demo_image(
            synthetic_patient_key=patient.patient_key,
            manifest_path=settings.demo_manifest_path,
            image_dir=settings.demo_image_dir,
            source_dataset=settings.demo_source_dataset,
            image_filename_override=settings.demo_subject_image_overrides.get(patient.patient_key),
        )
        return assignment.image_path, assignment

    resolved = image.expanduser().resolve()
    if not resolved.is_file():
        raise DemoServiceError(f"Input image does not exist: {resolved}")
    return resolved, None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _present_subject_image_context(
    *,
    patient: PatientListItem,
    image_path: Path,
    assignment: DemoImageAssignment | None,
    view_position: str,
    preview_width: int,
    terminal_truecolor: bool,
    launch_viewer: bool,
) -> None:
    """Show the selected subject, actual X-ray pixels, and safe provenance together."""

    source_dataset = (
        assignment.source_dataset if assignment is not None else "User-provided local demo image"
    )
    print("\n┌─ SUBJECT + X-RAY CONTEXT ─────────────────────────────────────────")
    print(f"│ Synthetic subject : {patient.display_name} ({patient.patient_key})")
    print(f"│ Demographics      : age {patient.age_years}; sex {patient.sex}; synthetic data only")
    print(f"│ Local image       : {image_path}")
    print(f"│ View position     : {view_position}")
    print(f"│ Source            : {source_dataset}")
    if assignment is not None:
        print(
            f"│ Image properties  : {assignment.width_pixels}×{assignment.height_pixels}; "
            f"mode {assignment.image_mode}"
        )
        print(
            "│ Source grouping   : "
            f"{assignment.source_group_id} (dataset grouping, not the synthetic subject)"
        )
        print(
            f"│ Manifest          : version {assignment.manifest_version}; "
            f"{assignment.manifest_split} split"
        )
        print(f"│ Source SHA-256    : {assignment.source_sha256}")
        print(f"│ Association       : {assignment.association_notice}")
        print("│ Reference labels  : withheld from the interactive workflow")
    else:
        print(f"│ Source SHA-256    : {_sha256(image_path)}")
        print("│ Association       : Local image paired with this synthetic subject for demo only.")
    print("├─ TERMINAL X-RAY PREVIEW ──────────────────────────────────────────")
    use_ansi_color = terminal_truecolor and sys.stdout.isatty() and "NO_COLOR" not in os.environ
    for line in render_terminal_xray(
        image_path,
        width=preview_width,
        use_ansi_color=use_ansi_color,
    ):
        print(f"  {line}")
    print("└───────────────────────────────────────────────────────────────────")
    _present_image(image_path, launch_viewer=launch_viewer)


def _present_image(image_path: Path, *, launch_viewer: bool) -> bool:
    """Present an image through the host viewer and always print its exact path."""

    print(f"\nX-ray image: {image_path}")
    if not launch_viewer:
        print("Image viewer launch disabled; open the path above to inspect the image.")
        return False

    if sys.platform == "darwin":
        command = ("open", str(image_path))
    elif os.name == "nt":
        command = ("cmd", "/c", "start", "", str(image_path))
    else:
        opener = shutil.which("xdg-open")
        if opener is None:
            print("No supported image viewer launcher was found; open the path above manually.")
            return False
        command = (opener, str(image_path))

    try:
        subprocess.Popen(  # noqa: S603
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        print(f"Could not launch the image viewer ({error}); open the path above manually.")
        return False
    print("Opened the image in the operating system viewer.")
    return True


def _print_snapshot_for_human(snapshot: StudyWorkflowSnapshot) -> None:
    print("\nSynthetic patient context")
    print(
        f"  {snapshot.patient_display_name} ({snapshot.patient_key}); "
        f"age {snapshot.age_years}; sex {snapshot.sex}; "
        f"smoking status {snapshot.smoking_status}"
    )
    print(f"  Symptoms: {', '.join(snapshot.symptoms)}")
    print(f"  History: {', '.join(snapshot.history)}")
    print("\nClassifier output — unconfirmed model scores, not diagnoses")
    print("  Label                    Probability  Threshold  Above threshold")
    for finding in snapshot.prediction.findings:
        print(
            f"  {finding.label:<24} {finding.probability:>10.4f}  "
            f"{finding.threshold:>9.4f}  {'yes' if finding.threshold_positive else 'no'}"
        )
    if snapshot.prediction.localization_candidates:
        print("\nCoarse CAM localization candidates — unvalidated, not lesion detections")
        for candidate in snapshot.prediction.localization_candidates:
            print(
                f"  {candidate.label:<24} "
                f"x={candidate.x_min}:{candidate.x_max} "
                f"y={candidate.y_min}:{candidate.y_max} "
                f"({candidate.image_width}x{candidate.image_height})"
            )
    print(
        "\nThreshold status is not severity. Severity must be assigned manually "
        "by the simulated clinician."
    )


def _present_localization_overlay(
    *,
    image_path: Path,
    snapshot: StudyWorkflowSnapshot,
    output_dir: Path,
    launch_viewer: bool,
) -> Path | None:
    """Create and present a derived overlay while retaining the original image."""

    candidates = snapshot.prediction.localization_candidates
    if not candidates:
        print(
            "\nNo threshold-positive CAM localization candidates were available; "
            "the original X-ray remains the only image."
        )
        return None

    overlay_path = render_localization_overlay(
        image_path,
        candidates,
        output_path=output_dir / f"{snapshot.study_id}_cam_candidates.png",
    )
    print("\nOriginal + localization visualization")
    print(f"  Original (unaltered): {image_path}")
    print(f"  Derived red-box overlay: {overlay_path}")
    print(
        "  Overlay warning: weakly supervised CAM candidates are unvalidated "
        "and are not lesion detections."
    )
    _present_image(overlay_path, launch_viewer=launch_viewer)
    return overlay_path


def _present_supervised_detector(
    *,
    checkpoint_path: Path,
    image_path: Path,
    output_dir: Path,
    artifact_stem: str,
    requested_device: str,
    score_threshold: float,
    launch_viewer: bool,
    present: bool = True,
) -> DetectionArtifacts:
    """Run and present the explicitly enabled detector outside workflow state."""

    artifacts = create_supervised_detection_artifacts(
        checkpoint_path=checkpoint_path,
        image_path=image_path,
        output_dir=output_dir,
        artifact_stem=artifact_stem,
        requested_device=requested_device,
        score_threshold=score_threshold,
    )
    if present:
        print("\nOriginal + supervised RetinaNet visualization")
        print(f"  Original (unaltered): {image_path}")
        print(f"  Separate red-box overlay: {artifacts.overlay_path}")
        print(f"  Checksummed provenance JSON: {artifacts.report_path}")
        print(f"  JSON SHA-256 sidecar: {artifacts.report_checksum_path}")
        print(f"  Trained detector candidates: {len(artifacts.result.candidates)}")
        print(
            "  Detector warning: trained only on the limited NIH eight-finding box "
            "subset; not clinically validated and separate from CAM."
        )
        _present_image(artifacts.overlay_path, launch_viewer=launch_viewer)
    return artifacts


def _prompt_review(snapshot: StudyWorkflowSnapshot) -> tuple[str, tuple[str, ...], str, str]:
    decision = _prompt_choice("Simulated clinician decision", ("accept", "edit", "reject"))
    if decision == "accept":
        reviewed_findings = snapshot.prediction.threshold_positive_labels
    elif decision == "reject":
        reviewed_findings = ()
    else:
        labels = tuple(item.label for item in snapshot.prediction.findings)
        while True:
            entered = input(
                "Retained findings, comma-separated exactly as shown (leave blank for none): "
            ).strip()
            reviewed_findings = tuple(item.strip() for item in entered.split(",") if item.strip())
            unknown = tuple(item for item in reviewed_findings if item not in labels)
            if unknown:
                print(f"Unknown findings: {', '.join(unknown)}")
                continue
            if len(set(reviewed_findings)) != len(reviewed_findings):
                print("Each retained finding may be entered only once.")
                continue
            if set(reviewed_findings) == set(snapshot.prediction.threshold_positive_labels):
                print("An edit must differ from the threshold-positive finding set.")
                continue
            break
    severity = _prompt_choice(
        "Manually assign severity",
        ("not_assessed", "mild", "moderate", "severe"),
        default="not_assessed",
    )
    notes = input("Optional simulated-clinician notes: ").strip()
    return decision, reviewed_findings, severity, notes


def _print_draft_for_human(snapshot: StudyWorkflowSnapshot) -> None:
    if snapshot.draft is None:
        raise DemoServiceError("The generated clinician draft could not be loaded.")
    payload = snapshot.draft.payload
    print("\nStructured LLM clinician decision-support draft")
    print(f"  Provider/model: {snapshot.draft.provider_name}/{snapshot.draft.model_name}")
    print(f"  Potential findings: {', '.join(payload.potential_imaging_findings) or 'none'}")
    print("  LLM decision trace (high-level; not hidden chain-of-thought):")
    print("    - Retrieved synthetic context, classifier output, and clinician review.")
    print(
        "    - Carried forward clinician-reviewed findings: "
        f"{', '.join(payload.potential_imaging_findings) or 'none'}."
    )
    print(
        "    - Preserved "
        f"{len(payload.missing_or_conflicting_information)} missing/conflicting information items "
        f"and proposed {len(payload.general_educational_options)} educational options."
    )
    print("  Relevant synthetic context:")
    for item in payload.relevant_synthetic_patient_context:
        print(f"    - {item}")
    print("  Missing or conflicting information:")
    for item in payload.missing_or_conflicting_information:
        print(f"    - {item}")
    print("  Clinician considerations:")
    for item in payload.clinician_considerations:
        print(f"    - {item}")
    print("  General educational options:")
    for item in payload.general_educational_options:
        print(f"    - {item}")
    print(f"  Draft patient-friendly explanation: {payload.patient_friendly_explanation}")
    print("  Application-built grounded-claim ledger:")
    for claim in payload.grounded_claims:
        source_ids = ", ".join(claim.source_record_identifiers) or "no case record"
        print(f"    - [{claim.evidence_class.value}] {claim.text} (sources: {source_ids})")
    warnings = content_warnings(payload, patient_facing=False)
    if warnings:
        print(f"  ⚠ Advisory content flag: {', '.join(warnings)}.")
    print("  This draft is not approved and cannot yet produce a patient message.")


def _run_professional_research_chat(
    provider: LLMProvider,
    snapshot: StudyWorkflowSnapshot,
    *,
    operator_assertion: str,
    export_dir: Path,
    export_transcript: bool,
) -> tuple[int, Path | None]:
    if snapshot.draft is None:
        raise DemoServiceError("A structured draft is required before professional chat.")
    if not isinstance(provider, ProfessionalResearchChatProvider):
        raise DemoServiceError(
            "Professional research chat requires the local Ollama provider "
            "or explicit deterministic mock mode."
        )
    context = ProfessionalResearchContext.from_draft(snapshot.draft.payload)
    session = ProfessionalResearchChatSession(
        provider=provider,
        context=context,
        operator_assertion=operator_assertion,
    )

    print(f"\n{PROFESSIONAL_RESEARCH_BANNER}")
    print(f"  Operator assertion accepted: {PROFESSIONAL_OPERATOR_ASSERTION}")
    print(
        "  Discuss interpretations, differentials, care pathways, tests, treatments, "
        "medications, monitoring, escalation, alternatives, and uncertainty in any "
        "useful professional format."
    )
    print(
        "  The response must keep recorded evidence, model output, clinician review, "
        "general information, and unknowns distinct."
    )
    print("  History is in memory only. Type done to finish.")
    while True:
        question = input("\nProfessional: ").strip()
        if question.lower() in {"done", "exit", "quit"}:
            break
        if not question:
            continue
        response = session.ask(question)
        print(f"\nLLM: {response}")
    exported_path = None
    if export_transcript and session.messages:
        exported_path = session.export_transcript(export_dir=export_dir)
        print(f"  Explicit ignored local transcript export: {exported_path}")
    elif session.messages:
        print("  Ephemeral transcript discarded; no workflow record was written.")
    return len(session.messages), exported_path


def _run_guided_demo(
    arguments: argparse.Namespace,
    settings: LocalDemoSettings,
    llm_settings: LLMSettings,
    provider: LLMProvider,
    connection_status: dict[str, Any],
) -> int:
    service = _service(settings, llm_settings, provider)
    print(SAFETY_NOTICE)
    if connection_status["configured_provider"] == "ollama":
        print(
            "LLM connection: local Ollama loopback service; "
            f"model {connection_status['provider_model']}."
        )
    elif connection_status["real_provider_connected"]:
        print(
            "LLM connection: OpenRouter authenticated through a hidden getpass "
            f"prompt; model {connection_status['provider_model']}."
        )
    else:
        print("LLM connection: explicit offline mock mode; no network request.")
    patient = _prompt_patient(service, arguments.patient_key)
    image_path, image_assignment = _resolve_demo_image(
        arguments.image,
        patient=patient,
        settings=settings,
    )
    if (
        image_assignment is not None
        and arguments.view_position is not None
        and arguments.view_position != image_assignment.view_position
    ):
        raise DemoServiceError(
            "The requested view position conflicts with the assigned image manifest."
        )
    view_position = (
        arguments.view_position
        or (image_assignment.view_position if image_assignment is not None else None)
        or _prompt_choice(
            "X-ray view position",
            ("pa", "ap"),
            default="pa",
        ).upper()
    )
    _present_subject_image_context(
        patient=patient,
        image_path=image_path,
        assignment=image_assignment,
        view_position=view_position,
        preview_width=settings.terminal_preview_width,
        terminal_truecolor=settings.terminal_truecolor,
        launch_viewer=not arguments.no_open_image,
    )

    print("\nVerifying the complete model bundle and running the classifier...")
    bundle = LocalModelBundle.load(
        settings.bundle_dir,
        device=arguments.device or settings.inference_device,
    )
    study_id, prediction_id = service.run_uploaded_inference(
        patient_id=patient.id,
        original_filename=image_path.name,
        image_bytes=image_path.read_bytes(),
        view_position=view_position,
        upload_dir=settings.database_path.parent / "uploads",
        bundle=bundle,
        source_dataset=(
            image_assignment.source_dataset
            if image_assignment is not None
            else "User-provided local demo image"
        ),
    )
    snapshot = service.get_study_workflow(study_id)
    _print_snapshot_for_human(snapshot)
    _present_localization_overlay(
        image_path=image_path,
        snapshot=snapshot,
        output_dir=settings.database_path.parent / "overlays",
        launch_viewer=not arguments.no_open_image,
    )
    if arguments.detector_checkpoint is not None:
        _present_supervised_detector(
            checkpoint_path=arguments.detector_checkpoint,
            image_path=image_path,
            output_dir=settings.database_path.parent / "supervised_localization",
            artifact_stem=study_id,
            requested_device=(
                arguments.detector_device or arguments.device or settings.inference_device
            ),
            score_threshold=(
                arguments.detector_score_threshold
                if arguments.detector_score_threshold is not None
                else 0.25
            ),
            launch_viewer=not arguments.no_open_image,
        )

    decision, reviewed_findings, severity, notes = _prompt_review(snapshot)
    review_id = service.record_review(
        study_id=study_id,
        reviewer_id=arguments.reviewer_id,
        decision=decision,
        reviewed_findings=reviewed_findings,
        severity=severity,
        notes=notes,
    )
    print(
        "\nSending the persisted synthetic patient context, immutable classifier "
        "record, and clinician review to the bounded LLM workflow."
    )
    draft_id = service.generate_draft(study_id)
    snapshot = service.get_study_workflow(study_id)
    _print_draft_for_human(snapshot)
    if arguments.export_research_chat and not arguments.professional_research_chat:
        raise DemoServiceError("--export-research-chat requires --professional-research-chat.")
    if arguments.professional_research_chat:
        _run_professional_research_chat(
            provider,
            snapshot,
            operator_assertion=PROFESSIONAL_OPERATOR_ASSERTION,
            export_dir=settings.database_path.parent / "research_chat",
            export_transcript=arguments.export_research_chat,
        )
    else:
        print(
            "\nProfessional research chat was not enabled. Pass "
            "--professional-research-chat to make the required operator assertion."
        )

    approval = _prompt_choice(
        "Approve or edit this draft for patient-message generation?",
        ("yes", "no"),
        default="no",
    )
    if approval == "no":
        print("No approval was recorded. Patient-message generation remains blocked.")
        return 0

    if snapshot.draft is None:
        raise DemoServiceError("The generated clinician draft could not be loaded.")
    default_summary = snapshot.draft.payload.patient_friendly_explanation
    entered_summary = input(
        "Approved patient-friendly summary (Enter keeps the displayed draft): "
    ).strip()
    approved_summary = entered_summary or default_summary
    default_steps = snapshot.draft.payload.general_educational_options
    entered_steps = input(
        "Approved educational next steps separated by | (Enter keeps the displayed options): "
    ).strip()
    approved_next_steps = (
        tuple(item.strip() for item in entered_steps.split("|") if item.strip())
        if entered_steps
        else default_steps
    )
    approval_id = service.approve_draft(
        study_id=study_id,
        draft_id=draft_id,
        approver_id=arguments.approver_id,
        approved_summary=approved_summary,
        approved_next_steps=approved_next_steps,
    )
    message_id = service.generate_patient_message(study_id)
    completed = service.get_study_workflow(study_id)
    if completed.message is None:
        raise DemoServiceError("The approved patient message could not be loaded.")

    message = completed.message.payload
    print("\nFinal approved patient-friendly message")
    message_warnings = content_warnings(message, patient_facing=True)
    if message_warnings:
        print(f"  ⚠ Advisory content flag: {', '.join(message_warnings)}.")
    print(f"  {message.summary}")
    print("  Approved educational next steps:")
    for item in message.approved_next_steps:
        print(f"    - {item}")
    print("  Questions for the clinician:")
    for item in message.questions_for_clinician:
        print(f"    - {item}")
    print(f"  {message.safety_disclaimer}")
    print(
        f"\nWorkflow complete: {completed.workflow_state}. "
        f"study={study_id} prediction={prediction_id} review={review_id} "
        f"draft={draft_id} approval={approval_id} message={message_id}"
    )
    return 0


def _run_readiness(
    arguments: argparse.Namespace,
    connection_status: dict[str, Any],
) -> int:
    report = DemoReadinessAuditor(
        arguments.config,
        device=arguments.device,
    ).audit()
    serialized = report.model_dump(mode="json")
    if arguments.output is not None:
        output_path = arguments.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(serialized, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    _print(
        {
            "command": "readiness",
            "llm_connection": connection_status,
            "report": serialized,
        }
    )
    return 0 if report.ready else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command in {"demo", "predict"}:
        if arguments.detector_checkpoint is None and (
            arguments.detector_device is not None or arguments.detector_score_threshold is not None
        ):
            parser.error(
                "--detector-device and --detector-score-threshold require --detector-checkpoint."
            )
        if arguments.detector_score_threshold is not None and not (
            0 <= arguments.detector_score_threshold <= 1
        ):
            parser.error("--detector-score-threshold must be in [0, 1].")

    try:
        settings = load_local_demo_settings(arguments.config)
        llm_settings, provider, connection_status = _load_provider()
        if arguments.command == "readiness":
            return _run_readiness(arguments, connection_status)
        if arguments.command == "llm-status":
            _print(
                {
                    "command": "llm-status",
                    **connection_status,
                }
            )
            return 0

        if arguments.command == "demo":
            return _run_guided_demo(
                arguments,
                settings,
                llm_settings,
                provider,
                connection_status,
            )

        service = _service(settings, llm_settings, provider)
        if arguments.command == "patients":
            output = {
                "command": "patients",
                "patients": [item.model_dump(mode="json") for item in service.list_patients()],
            }
        elif arguments.command == "studies":
            patient_id = _patient_id(
                service,
                patient_key=arguments.patient_key,
                patient_id=arguments.patient_id,
            )
            output = {
                "command": "studies",
                "patient_id": patient_id,
                "studies": [
                    item.model_dump(mode="json") for item in service.list_studies(patient_id)
                ],
            }
        elif arguments.command == "predict":
            patient_id = _patient_id(
                service,
                patient_key=arguments.patient_key,
            )
            image_path = arguments.image.expanduser().resolve()
            if not image_path.is_file():
                raise DemoServiceError(f"Input image does not exist: {image_path}")
            bundle = LocalModelBundle.load(
                settings.bundle_dir,
                device=arguments.device or settings.inference_device,
            )
            study_id, prediction_id = service.run_uploaded_inference(
                patient_id=patient_id,
                original_filename=image_path.name,
                image_bytes=image_path.read_bytes(),
                view_position=arguments.view_position,
                upload_dir=settings.database_path.parent / "uploads",
                bundle=bundle,
            )
            detector_artifacts = None
            if arguments.detector_checkpoint is not None:
                detector_artifacts = _present_supervised_detector(
                    checkpoint_path=arguments.detector_checkpoint,
                    image_path=image_path,
                    output_dir=settings.database_path.parent / "supervised_localization",
                    artifact_stem=study_id,
                    requested_device=(
                        arguments.detector_device or arguments.device or settings.inference_device
                    ),
                    score_threshold=(
                        arguments.detector_score_threshold
                        if arguments.detector_score_threshold is not None
                        else 0.25
                    ),
                    launch_viewer=False,
                    present=False,
                )
            output = {
                "command": "predict",
                "study_id": study_id,
                "prediction_id": prediction_id,
                "supervised_localization": (
                    {
                        "result": detector_artifacts.result.model_dump(mode="json"),
                        "overlay_path": str(detector_artifacts.overlay_path),
                        "report_path": str(detector_artifacts.report_path),
                        "report_checksum_path": str(detector_artifacts.report_checksum_path),
                        "persisted_to_workflow_database": False,
                    }
                    if detector_artifacts is not None
                    else None
                ),
                "workflow": _workflow_payload(service.get_study_workflow(study_id)),
            }
        elif arguments.command in {"show", "history", "state"}:
            snapshot = service.get_study_workflow(arguments.study_id)
            if arguments.command == "show":
                output = {
                    "command": "show",
                    "workflow": _workflow_payload(snapshot),
                }
            elif arguments.command == "history":
                output = {
                    "command": "history",
                    "study_id": snapshot.study_id,
                    "events": [item.model_dump(mode="json") for item in snapshot.events],
                }
            else:
                output = {
                    "command": "state",
                    "study_id": snapshot.study_id,
                    "workflow_state": snapshot.workflow_state,
                }
        elif arguments.command == "review":
            snapshot = service.get_study_workflow(arguments.study_id)
            if arguments.decision == "accept":
                reviewed_findings = snapshot.prediction.threshold_positive_labels
            elif arguments.decision == "reject":
                reviewed_findings = ()
            else:
                reviewed_findings = tuple(arguments.finding)
            review_id = service.record_review(
                study_id=arguments.study_id,
                reviewer_id=arguments.reviewer_id,
                decision=arguments.decision,
                reviewed_findings=reviewed_findings,
                severity=arguments.severity,
                notes=arguments.notes,
            )
            output = {
                "command": "review",
                "review_id": review_id,
                "workflow": _workflow_payload(service.get_study_workflow(arguments.study_id)),
            }
        elif arguments.command == "draft":
            draft_id = service.generate_draft(arguments.study_id)
            snapshot = service.get_study_workflow(arguments.study_id)
            output = {
                "command": "draft",
                "draft_id": draft_id,
                "content_warnings": (
                    list(content_warnings(snapshot.draft.payload, patient_facing=False))
                    if snapshot.draft is not None
                    else []
                ),
                "workflow": _workflow_payload(snapshot),
            }
        elif arguments.command == "professional-chat":
            snapshot = service.get_study_workflow(arguments.study_id)
            message_count, exported_path = _run_professional_research_chat(
                provider,
                snapshot,
                operator_assertion=arguments.operator_assertion,
                export_dir=settings.database_path.parent / "research_chat",
                export_transcript=arguments.export_transcript,
            )
            output = {
                "command": "professional-chat",
                "study_id": snapshot.study_id,
                "ephemeral_message_count": message_count,
                "workflow_records_written": 0,
                "transcript_exported": exported_path is not None,
                "export_path": str(exported_path) if exported_path is not None else None,
            }
        elif arguments.command == "approve":
            snapshot = service.get_study_workflow(arguments.study_id)
            if snapshot.draft is None:
                raise DemoServiceError("The study has no current structured draft.")
            draft_id = arguments.draft_id or snapshot.draft.id
            approval_id = service.approve_draft(
                study_id=arguments.study_id,
                draft_id=draft_id,
                approver_id=arguments.approver_id,
                approved_summary=arguments.summary,
                approved_next_steps=tuple(arguments.next_step),
            )
            output = {
                "command": "approve",
                "approval_id": approval_id,
                "workflow": _workflow_payload(service.get_study_workflow(arguments.study_id)),
            }
        else:
            message_id = service.generate_patient_message(arguments.study_id)
            snapshot = service.get_study_workflow(arguments.study_id)
            output = {
                "command": "message",
                "message_id": message_id,
                "content_warnings": (
                    list(content_warnings(snapshot.message.payload, patient_facing=True))
                    if snapshot.message is not None
                    else []
                ),
                "workflow": _workflow_payload(snapshot),
            }
    except (AgentError, ProviderResponseError) as error:
        display_content = getattr(error, "display_content", None)
        if display_content:
            print("\n⚠ Unvalidated LLM response displayed for clinician review.")
            print(display_content)
            print(
                "This response was not persisted because its structure or source grounding failed."
            )
        parser.exit(2, f"CLI command failed: {error}\n")
    except CLI_ERRORS as error:
        parser.exit(2, f"CLI command failed: {error}\n")

    _print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
