"""Append a simulated-clinician review without overwriting model output."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from cxr_poc import SAFETY_NOTICE
from cxr_poc.database.repository import (
    Database,
    PersistenceError,
    record_clinician_review,
)
from cxr_poc.database.schemas import (
    ClinicianReviewCreate,
    ReviewDecision,
    Severity,
)
from cxr_poc.database.settings import (
    LocalDemoSettingsError,
    load_local_demo_settings,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prediction-id", required=True)
    parser.add_argument("--reviewer-id", default="SIM-CLINICIAN-001")
    parser.add_argument(
        "--decision",
        required=True,
        choices=tuple(decision.value for decision in ReviewDecision),
    )
    parser.add_argument(
        "--finding",
        action="append",
        default=[],
        help="Clinician-final finding; repeat for multiple labels.",
    )
    parser.add_argument(
        "--severity",
        required=True,
        choices=tuple(severity.value for severity in Severity),
        help="Manual simulated-clinician entry; never inferred from probability.",
    )
    parser.add_argument("--notes", default="")
    arguments = parser.parse_args(argv)

    try:
        settings = load_local_demo_settings(arguments.config)
        database = Database.create(settings.database_path)
        database.initialize()
        review_input = ClinicianReviewCreate(
            reviewer_id=arguments.reviewer_id,
            decision=arguments.decision,
            reviewed_findings=tuple(arguments.finding),
            severity=arguments.severity,
            notes=arguments.notes,
        )
        with database.session() as session, session.begin():
            review = record_clinician_review(
                session,
                prediction_id=arguments.prediction_id,
                review=review_input,
            )
            output = {
                "safety_notice": SAFETY_NOTICE,
                "clinical_use": False,
                "review_id": review.id,
                "prediction_id": review.prediction_id,
                "decision": review.decision,
                "reviewed_findings": review.reviewed_findings,
                "severity": review.severity,
                "severity_source": review.severity_source,
                "original_prediction_overwritten": False,
            }
    except (
        LocalDemoSettingsError,
        PersistenceError,
        SQLAlchemyError,
        ValidationError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(2, f"Clinician review failed: {error}\n")

    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
