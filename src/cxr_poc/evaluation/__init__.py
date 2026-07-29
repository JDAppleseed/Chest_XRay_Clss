"""Versioned research evaluation for local chest X-ray models."""

from cxr_poc.evaluation.artifacts import (
    EvaluationArtifactError,
    PredictionArtifact,
    load_prediction_artifact,
    prediction_frame_from_arrays,
    write_prediction_artifact,
)
from cxr_poc.evaluation.external import (
    CHEXPERT_TO_NIH_DIRECT_LABEL_MAP,
    VINDR_TO_NIH_DIRECT_LABEL_MAP,
    assert_external_patient_isolation,
    build_chexpert_external_manifest,
    build_vindr_external_localization_manifest,
    load_external_adapter_artifact,
)
from cxr_poc.evaluation.runner import (
    NIH_CHESTXRAY14_LABEL_ORDER,
    ResearchEvaluationOutputs,
    project_nih_thresholds_to_artifact_labels,
    run_research_evaluation,
)

__all__ = [
    "CHEXPERT_TO_NIH_DIRECT_LABEL_MAP",
    "EvaluationArtifactError",
    "NIH_CHESTXRAY14_LABEL_ORDER",
    "PredictionArtifact",
    "ResearchEvaluationOutputs",
    "VINDR_TO_NIH_DIRECT_LABEL_MAP",
    "assert_external_patient_isolation",
    "build_chexpert_external_manifest",
    "build_vindr_external_localization_manifest",
    "load_external_adapter_artifact",
    "load_prediction_artifact",
    "prediction_frame_from_arrays",
    "project_nih_thresholds_to_artifact_labels",
    "run_research_evaluation",
    "write_prediction_artifact",
]
