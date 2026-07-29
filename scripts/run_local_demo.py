"""Run verified local inference and persist it with a synthetic patient."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from cxr_poc import SAFETY_NOTICE
from cxr_poc.database.repository import (
    Database,
    PersistenceError,
    create_imaging_study,
    record_model_prediction,
    seed_synthetic_patients,
)
from cxr_poc.database.settings import (
    LocalDemoSettingsError,
    load_local_demo_settings,
)
from cxr_poc.database.synthetic import generate_synthetic_patients
from cxr_poc.model.inference import BundleError, LocalModelBundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--patient-key")
    parser.add_argument("--view-position", choices=("PA", "AP"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    arguments = parser.parse_args(argv)

    try:
        settings = load_local_demo_settings(arguments.config)
        generated_patients = generate_synthetic_patients(
            settings.patient_count,
            seed=settings.synthetic_seed,
        )
        selected_patient_key = arguments.patient_key or generated_patients[0].patient_key

        database = Database.create(settings.database_path)
        database.initialize()
        with database.session() as session, session.begin():
            seed_synthetic_patients(session, generated_patients)

        bundle = LocalModelBundle.load(
            settings.bundle_dir,
            device=arguments.device or settings.inference_device,
        )
        inference = bundle.predict(arguments.image)

        with database.session() as session, session.begin():
            study = create_imaging_study(
                session,
                patient_key=selected_patient_key,
                image_path=arguments.image,
                view_position=arguments.view_position,
            )
            prediction = record_model_prediction(
                session,
                study_id=study.id,
                result=inference,
            )
            study_id = study.id
            prediction_id = prediction.id
    except (
        BundleError,
        LocalDemoSettingsError,
        PersistenceError,
        SQLAlchemyError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(2, f"Local demo failed: {error}\n")

    output = {
        "safety_notice": SAFETY_NOTICE,
        "clinical_use": False,
        "database_path": str(settings.database_path),
        "patient_key": selected_patient_key,
        "study_id": study_id,
        "prediction_id": prediction_id,
        "model_version": inference.model_version,
        "bundle_manifest_sha256": inference.bundle_manifest_sha256,
        "input_sha256": inference.input_sha256,
        "device": inference.device,
        "positive_labels": list(inference.positive_labels),
        "finding_count": len(inference.findings),
        "localization_candidates": [
            candidate.model_dump(mode="json") for candidate in inference.localization_candidates
        ],
        "localization_notice": (
            "Bounding boxes are coarse weakly supervised CAM candidates, not "
            "validated lesion detections."
        ),
        "severity": "not_assessed",
        "severity_note": "Severity is not inferred; it requires simulated clinician entry.",
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
