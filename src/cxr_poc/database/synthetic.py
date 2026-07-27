"""Deterministic generation of clearly labeled synthetic demo patients."""

from __future__ import annotations

import random

from cxr_poc.database.schemas import (
    SmokingStatus,
    SyntheticPatientCreate,
    SyntheticSex,
)

GENERATOR_VERSION = "deterministic-synthetic-v1"
SYMPTOM_OPTIONS = (
    "none_reported",
    "cough",
    "shortness_of_breath",
    "fever",
    "chest_discomfort",
)
HISTORY_OPTIONS = (
    "none_reported",
    "asthma",
    "copd",
    "heart_failure",
    "prior_pneumonia",
)


def generate_synthetic_patients(
    count: int,
    *,
    seed: int,
) -> tuple[SyntheticPatientCreate, ...]:
    """Create deterministic non-identifying records for demonstration only."""

    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 1000:
        raise ValueError("Synthetic patient count must be an integer from 1 to 1000.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Synthetic patient seed must be an integer.")

    generator = random.Random(seed)
    patients: list[SyntheticPatientCreate] = []
    sexes = tuple(SyntheticSex)
    smoking_statuses = tuple(SmokingStatus)
    for index in range(1, count + 1):
        symptom = generator.choice(SYMPTOM_OPTIONS)
        history = generator.choice(HISTORY_OPTIONS)
        patients.append(
            SyntheticPatientCreate(
                patient_key=f"SYN-{index:06d}",
                display_name=f"Synthetic Patient {index:06d}",
                age_years=generator.randint(18, 90),
                sex=generator.choice(sexes),
                smoking_status=generator.choice(smoking_statuses),
                symptoms=(symptom,),
                history=(history,),
                generator_seed=seed,
                generator_version=GENERATOR_VERSION,
            )
        )
    return tuple(patients)
