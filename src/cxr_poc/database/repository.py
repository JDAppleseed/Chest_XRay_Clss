"""SQLite initialization and append-only persistence services."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from cxr_poc.database.models import (
    Base,
    ClinicianReview,
    ImagingStudy,
    ModelPrediction,
    PredictionFinding,
    PredictionLocalization,
    SyntheticPatient,
)
from cxr_poc.database.schemas import (
    ClinicianReviewCreate,
    ReviewDecision,
    SyntheticPatientCreate,
)
from cxr_poc.model.inference import InferenceResult

SYNTHETIC_ASSOCIATION_NOTICE = (
    "Dataset image associated with a synthetic demonstration patient only."
)


class PersistenceError(RuntimeError):
    """Raised when a persistence operation would violate provenance."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Database:
    """Initialized SQLite engine and session factory."""

    path: Path
    engine: Engine
    session_factory: sessionmaker[Session]

    @classmethod
    def create(cls, path: str | Path) -> Database:
        """Create a SQLite handle with enforced foreign keys."""

        resolved_path = Path(path).expanduser().resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(f"sqlite+pysqlite:///{resolved_path}", future=True)

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return cls(
            path=resolved_path,
            engine=engine,
            session_factory=sessionmaker(
                bind=engine,
                expire_on_commit=False,
                future=True,
            ),
        )

    def initialize(self) -> None:
        """Create the current milestone's tables."""

        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        """Open a caller-controlled SQLAlchemy session."""

        return self.session_factory()


def seed_synthetic_patients(
    session: Session,
    records: tuple[SyntheticPatientCreate, ...],
) -> tuple[SyntheticPatient, ...]:
    """Insert deterministic synthetic patients or verify exact existing rows."""

    persisted: list[SyntheticPatient] = []
    for record in records:
        existing = session.scalar(
            select(SyntheticPatient).where(SyntheticPatient.patient_key == record.patient_key)
        )
        expected = {
            "display_name": record.display_name,
            "age_years": record.age_years,
            "sex": record.sex.value,
            "smoking_status": record.smoking_status.value,
            "symptoms": list(record.symptoms),
            "history": list(record.history),
            "generator_seed": record.generator_seed,
            "generator_version": record.generator_version,
            "is_synthetic": True,
        }
        if existing is not None:
            mismatches = [
                name for name, value in expected.items() if getattr(existing, name) != value
            ]
            if mismatches:
                raise PersistenceError(
                    f"Existing synthetic patient {record.patient_key} differs: {mismatches}"
                )
            persisted.append(existing)
            continue

        patient = SyntheticPatient(
            patient_key=record.patient_key,
            **expected,
        )
        session.add(patient)
        persisted.append(patient)
    session.flush()
    return tuple(persisted)


def create_imaging_study(
    session: Session,
    *,
    patient_key: str,
    image_path: str | Path,
    view_position: str,
    source_dataset: str = "NIH ChestX-ray14",
    image_filename: str | None = None,
) -> ImagingStudy:
    """Associate an input image with a synthetic patient and hash the bytes."""

    patient = session.scalar(
        select(SyntheticPatient).where(SyntheticPatient.patient_key == patient_key)
    )
    if patient is None or patient.is_synthetic is not True:
        raise PersistenceError(f"Synthetic patient does not exist: {patient_key}")
    if view_position not in {"PA", "AP"}:
        raise PersistenceError("View position must be PA or AP.")
    resolved_image = Path(image_path).expanduser().resolve()
    if not resolved_image.is_file():
        raise PersistenceError(f"Study image does not exist: {resolved_image}")
    persisted_filename = image_filename or resolved_image.name
    if persisted_filename != Path(persisted_filename).name:
        raise PersistenceError("Study image filename must not contain a path.")

    study = ImagingStudy(
        patient_id=patient.id,
        image_path=str(resolved_image),
        image_filename=persisted_filename,
        input_sha256=_sha256(resolved_image),
        view_position=view_position,
        source_dataset=source_dataset,
        association_notice=SYNTHETIC_ASSOCIATION_NOTICE,
    )
    session.add(study)
    session.flush()
    return study


def record_model_prediction(
    session: Session,
    *,
    study_id: str,
    result: InferenceResult,
) -> ModelPrediction:
    """Persist a complete inference result without exposing update behavior."""

    study = session.get(ImagingStudy, study_id)
    if study is None:
        raise PersistenceError(f"Imaging study does not exist: {study_id}")
    if study.input_sha256 != result.input_sha256:
        raise PersistenceError("Inference input checksum differs from the imaging study.")
    if Path(study.image_path).resolve() != Path(result.input_path).resolve():
        raise PersistenceError("Inference input path differs from the imaging study.")
    if len(result.findings) != len(result.label_order):
        raise PersistenceError("Inference findings do not match the label order.")

    finding_labels = tuple(finding.label for finding in result.findings)
    finding_indices = tuple(finding.label_index for finding in result.findings)
    if finding_labels != result.label_order:
        raise PersistenceError("Inference finding order differs from the label order.")
    if finding_indices != tuple(range(len(result.findings))):
        raise PersistenceError("Inference finding indices are not contiguous.")
    for finding in result.findings:
        expected_positive = finding.probability >= finding.threshold
        if finding.predicted_positive is not expected_positive:
            raise PersistenceError(
                f"Inference threshold decision is inconsistent for {finding.label}."
            )

    prediction = ModelPrediction(
        study_id=study.id,
        model_version=result.model_version,
        architecture=result.architecture,
        bundle_manifest_sha256=result.bundle_manifest_sha256,
        training_manifest_sha256=result.training_manifest_sha256,
        model_input_sha256=result.input_sha256,
        label_order=list(result.label_order),
        runtime_device=result.device,
        safety_notice=result.safety_notice,
        educational_only=result.educational_only,
        clinical_use=result.clinical_use,
        created_at_utc=result.created_at_utc,
        findings=[
            PredictionFinding(
                label_index=finding.label_index,
                label=finding.label,
                probability=finding.probability,
                threshold=finding.threshold,
                predicted_positive=finding.predicted_positive,
            )
            for finding in result.findings
        ],
        localizations=[
            PredictionLocalization(**candidate.model_dump())
            for candidate in result.localization_candidates
        ],
    )
    session.add(prediction)
    session.flush()
    return prediction


def record_clinician_review(
    session: Session,
    *,
    prediction_id: str,
    review: ClinicianReviewCreate,
) -> ClinicianReview:
    """Append a review while preserving the original model prediction."""

    prediction = session.scalar(
        select(ModelPrediction)
        .where(ModelPrediction.id == prediction_id)
        .options(selectinload(ModelPrediction.findings))
    )
    if prediction is None:
        raise PersistenceError(f"Model prediction does not exist: {prediction_id}")

    reviewed = tuple(review.reviewed_findings)
    reviewed_set = set(reviewed)
    if len(reviewed_set) != len(reviewed):
        raise PersistenceError("Reviewed findings cannot contain duplicates.")
    label_set = set(prediction.label_order)
    unknown = sorted(reviewed_set - label_set)
    if unknown:
        raise PersistenceError(f"Reviewed findings contain unknown labels: {unknown}")
    predicted_set = {finding.label for finding in prediction.findings if finding.predicted_positive}
    if review.decision is ReviewDecision.ACCEPT and reviewed_set != predicted_set:
        raise PersistenceError(
            "An accepted review must preserve the model's threshold-positive findings."
        )
    if review.decision is ReviewDecision.REJECT and reviewed_set:
        raise PersistenceError("A rejected review must contain no reviewed findings.")
    if review.decision is ReviewDecision.EDIT and reviewed_set == predicted_set:
        raise PersistenceError("An edited review must differ from the model findings.")

    ordered_reviewed = [label for label in prediction.label_order if label in reviewed_set]
    persisted_review = ClinicianReview(
        prediction_id=prediction.id,
        reviewer_id=review.reviewer_id,
        decision=review.decision.value,
        reviewed_findings=ordered_reviewed,
        severity=review.severity.value,
        severity_source="manual_simulated_clinician",
        notes=review.notes.strip(),
    )
    session.add(persisted_review)
    session.flush()
    return persisted_review


def load_study_history(session: Session, study_id: str) -> ImagingStudy:
    """Load the saved prediction and review history for one synthetic study."""

    study = session.scalar(
        select(ImagingStudy)
        .where(ImagingStudy.id == study_id)
        .options(
            selectinload(ImagingStudy.patient),
            selectinload(ImagingStudy.predictions).selectinload(ModelPrediction.findings),
            selectinload(ImagingStudy.predictions).selectinload(ModelPrediction.reviews),
        )
    )
    if study is None:
        raise PersistenceError(f"Imaging study does not exist: {study_id}")
    return study
