"""Human-readable Markdown rendering for a completed research evaluation."""

from __future__ import annotations

from typing import Any

from cxr_poc.evaluation.contracts import EvaluationRunManifest


def _number(value: object, digits: int = 3) -> str:
    if value is None:
        return "undefined"
    return f"{float(value):.{digits}f}"


def _ci(interval: dict[str, Any]) -> str:
    if interval["lower"] is None or interval["upper"] is None:
        return "undefined"
    return (
        f"{_number(interval['point_estimate'])} "
        f"[{_number(interval['lower'])}, {_number(interval['upper'])}]"
    )


def render_markdown_report(
    manifest: EvaluationRunManifest,
    classification: dict[str, Any],
    bootstrap: dict[str, Any],
    calibration: dict[str, Any],
    data_quality: dict[str, Any],
    subgroups: dict[str, Any],
) -> str:
    """Render the key metrics while preserving machine-readable detail separately."""

    macro = classification["macro"]
    micro = classification["micro"]
    macro_intervals = bootstrap["intervals"]["macro"]
    lines = [
        "# Research evaluation report",
        "",
        "> **Educational research only. Not for clinical use.**",
        "",
        f"- Evaluation ID: `{manifest.evaluation_id}`",
        f"- Model: `{manifest.model_version}` (`{manifest.architecture}`)",
        f"- Split: `{manifest.split}`",
        f"- Images: {classification['image_count']:,}",
        f"- Patients: {classification['patient_count']:,}",
        f"- Prediction artifact SHA-256: `{manifest.predictions_sha256}`",
        f"- Source split manifest SHA-256: `{manifest.source_manifest_sha256}`",
        f"- Threshold source: `{manifest.threshold_source}`",
        "",
        "## Aggregate classification",
        "",
        "| Metric | Macro | Macro patient-cluster CI | Micro |",
        "|---|---:|---:|---:|",
    ]
    for metric_name, title in (
        ("auroc", "AUROC"),
        ("auprc", "AUPRC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
        ("f1", "F1"),
        ("accuracy", "Label-wise accuracy"),
        ("brier_score", "Brier score"),
    ):
        interval = macro_intervals.get(metric_name)
        lines.append(
            "| "
            + " | ".join(
                (
                    title,
                    _number(macro.get(metric_name)),
                    _ci(interval) if interval is not None else "not bootstrapped",
                    _number(micro.get(metric_name)),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            (
                f"Intervals are {bootstrap['confidence_level']:.1%} percentile intervals "
                f"from {bootstrap['replicates']:,} patient-cluster bootstrap replicates. "
                "All images from each sampled patient remain together."
            ),
            "",
            (
                "Macro sensitivity at 90% or greater specificity: "
                + _number(
                    classification["operating_point_sensitivity_at_90_percent_specificity"][
                        "macro_sensitivity"
                    ]
                )
                + ". Its curve-derived thresholds are descriptive only and do not replace "
                "validation-frozen operating thresholds."
            ),
            "",
            "## Per-label results",
            "",
            "| Label | Positives | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in manifest.label_order:
        metrics = classification["per_label"][label]
        label_calibration = calibration["per_label"][label]
        lines.append(
            "| "
            + " | ".join(
                (
                    label,
                    str(metrics["positive_support"]),
                    _number(metrics["auroc"]),
                    _number(metrics["auprc"]),
                    _number(metrics["sensitivity"]),
                    _number(metrics["specificity"]),
                    _number(metrics["f1"]),
                    _number(metrics["brier_score"]),
                    _number(label_calibration["expected_calibration_error"]),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Accuracy is not a primary selection metric because negative label instances "
            "dominate this multilabel dataset. Macro AUPRC is the primary research objective; "
            "calibration and per-label operating characteristics are guardrails.",
            "",
            "## Data quality and demographics",
            "",
        ]
    )
    if data_quality.get("status") == "not_evaluated":
        lines.append(
            "NIH demographic metadata was not supplied. Age, sex, and AP/PA subgroup "
            "analysis was not performed."
        )
    else:
        lines.extend(
            [
                "- Demographics were used for evaluation only, never as model inputs.",
                f"- Metadata-matched images: {data_quality['metadata_matched_images']:,}",
                f"- Missing metadata rows: {data_quality['metadata_missing_images']:,}",
                f"- Valid age images: {data_quality['valid_age_images']:,}",
                (
                    "- Quarantined invalid/missing age images: "
                    f"{data_quality['quarantined_age_images']:,}"
                ),
                f"- Unknown sex images: {data_quality['unknown_sex_images']:,}",
                f"- Unknown view images: {data_quality['unknown_view_images']:,}",
                "",
                "Quarantined ages remain in overall classification metrics but are excluded "
                "from age subgroup metrics.",
            ]
        )
    lines.extend(["", "## Exploratory subgroup coverage", ""])
    if subgroups.get("status") == "not_evaluated":
        lines.append("Subgroup analysis was not evaluated because metadata was not supplied.")
    else:
        lines.extend(
            [
                "| Dimension | Group | Images | Patients | Status | Macro AUPRC |",
                "|---|---|---:|---:|---|---:|",
            ]
        )
        for dimension, dimension_report in subgroups["dimensions"].items():
            for group, group_report in dimension_report["groups"].items():
                metrics = group_report.get("metrics")
                macro_auprc = metrics["macro"]["auprc"] if metrics else None
                lines.append(
                    "| "
                    + " | ".join(
                        (
                            dimension,
                            group,
                            str(group_report["image_count"]),
                            str(group_report["patient_count"]),
                            group_report["status"],
                            _number(macro_auprc),
                        )
                    )
                    + " |"
                )
        lines.extend(
            [
                "",
                "Subgroup differences are descriptive and may reflect prevalence, label "
                "quality, acquisition, or site effects. They are not causal fairness conclusions.",
            ]
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- NIH labels are report-derived and noisy.",
            "- Internal held-out performance is not external or prospective validation.",
            "- Undefined metrics remain null when a subgroup or bootstrap replicate lacks a class.",
            "- This report does not establish diagnostic, treatment, or clinical safety claims.",
            "",
            "Machine-readable results, calibration bins, subgroup metrics, quarantine records, "
            "and content hashes live beside this report.",
            "",
        ]
    )
    return "\n".join(lines)
