"""Class-matched localization metrics for supervised chest X-ray detectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch

from cxr_poc.data.localization_manifest import NIH_BBOX_LABELS

OverlapKind = Literal["iou", "iobb"]


def _array(value: Any, *, dtype: np.dtype[Any]) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _validate_records(
    targets: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    label_count: int,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    if len(targets) != len(predictions):
        raise ValueError("Targets and predictions must contain the same number of images.")
    if not targets:
        raise ValueError("At least one image is required for localization evaluation.")

    normalized_targets: list[dict[str, np.ndarray]] = []
    normalized_predictions: list[dict[str, np.ndarray]] = []
    for target, prediction in zip(targets, predictions, strict=True):
        target_boxes = _array(target.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        target_labels = _array(target.get("labels", []), dtype=np.int64).reshape(-1)
        predicted_boxes = _array(prediction.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        predicted_labels = _array(prediction.get("labels", []), dtype=np.int64).reshape(-1)
        predicted_scores = _array(prediction.get("scores", []), dtype=np.float64).reshape(-1)
        if len(target_boxes) != len(target_labels):
            raise ValueError("Every target box must have one class label.")
        if not (len(predicted_boxes) == len(predicted_labels) == len(predicted_scores)):
            raise ValueError("Every predicted box must have one class label and score.")
        for boxes, name in ((target_boxes, "target"), (predicted_boxes, "predicted")):
            if not np.isfinite(boxes).all():
                raise ValueError(f"{name.title()} boxes must contain finite coordinates.")
            if len(boxes) and (
                (boxes[:, 0] >= boxes[:, 2]).any() or (boxes[:, 1] >= boxes[:, 3]).any()
            ):
                raise ValueError(f"{name.title()} boxes must enclose positive areas.")
        for labels, name in ((target_labels, "target"), (predicted_labels, "predicted")):
            if len(labels) and ((labels < 1).any() or (labels > label_count).any()):
                raise ValueError(f"{name.title()} labels fall outside the detector vocabulary.")
        if not np.isfinite(predicted_scores).all():
            raise ValueError("Prediction scores must be finite.")
        if len(predicted_scores) and ((predicted_scores < 0).any() or (predicted_scores > 1).any()):
            raise ValueError("Prediction scores must be probabilities in [0, 1].")
        normalized_targets.append({"boxes": target_boxes, "labels": target_labels})
        normalized_predictions.append(
            {
                "boxes": predicted_boxes,
                "labels": predicted_labels,
                "scores": predicted_scores,
            }
        )
    return normalized_targets, normalized_predictions


def box_iou(box: np.ndarray, other: np.ndarray) -> float:
    """Intersection over union for two ``x_min, y_min, x_max, y_max`` boxes."""

    intersection_width = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    intersection_height = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    intersection = intersection_width * intersection_height
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    other_area = (other[2] - other[0]) * (other[3] - other[1])
    union = box_area + other_area - intersection
    return float(intersection / union) if union > 0 else 0.0


def box_iobb(detected_box: np.ndarray, ground_truth_box: np.ndarray) -> float:
    """Intersection over detected-box area (IoBB)."""

    intersection_width = max(
        0.0,
        min(detected_box[2], ground_truth_box[2]) - max(detected_box[0], ground_truth_box[0]),
    )
    intersection_height = max(
        0.0,
        min(detected_box[3], ground_truth_box[3]) - max(detected_box[1], ground_truth_box[1]),
    )
    intersection = intersection_width * intersection_height
    detected_area = (detected_box[2] - detected_box[0]) * (detected_box[3] - detected_box[1])
    return float(intersection / detected_area) if detected_area > 0 else 0.0


def _overlap(detected: np.ndarray, ground_truth: np.ndarray, kind: OverlapKind) -> float:
    return box_iou(detected, ground_truth) if kind == "iou" else box_iobb(detected, ground_truth)


def _ranked_detections(
    predictions: Sequence[dict[str, np.ndarray]],
    *,
    label_index: int | None,
    score_floor: float,
) -> list[tuple[float, int, int, np.ndarray]]:
    ranked: list[tuple[float, int, int, np.ndarray]] = []
    for image_index, prediction in enumerate(predictions):
        for box, label, score in zip(
            prediction["boxes"],
            prediction["labels"],
            prediction["scores"],
            strict=True,
        ):
            integer_label = int(label)
            if score < score_floor or (label_index is not None and integer_label != label_index):
                continue
            ranked.append((float(score), image_index, integer_label, box))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], *item[3].tolist()))
    return ranked


def _ground_truth_count(targets: Sequence[dict[str, np.ndarray]], label_index: int | None) -> int:
    if label_index is None:
        return sum(len(target["labels"]) for target in targets)
    return sum(int((target["labels"] == label_index).sum()) for target in targets)


def _match_ranked(
    targets: Sequence[dict[str, np.ndarray]],
    ranked: Sequence[tuple[float, int, int, np.ndarray]],
    *,
    threshold: float,
    kind: OverlapKind,
) -> tuple[np.ndarray, np.ndarray]:
    matched: list[set[int]] = [set() for _ in targets]
    true_positives: list[float] = []
    false_positives: list[float] = []
    for _, image_index, label_index, detected_box in ranked:
        target = targets[image_index]
        candidates = np.flatnonzero(target["labels"] == label_index)
        best_index: int | None = None
        best_overlap = -1.0
        for candidate_index in candidates:
            integer_index = int(candidate_index)
            if integer_index in matched[image_index]:
                continue
            overlap = _overlap(detected_box, target["boxes"][integer_index], kind)
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = integer_index
        if best_index is not None and best_overlap >= threshold:
            matched[image_index].add(best_index)
            true_positives.append(1.0)
            false_positives.append(0.0)
        else:
            true_positives.append(0.0)
            false_positives.append(1.0)
    return np.asarray(true_positives), np.asarray(false_positives)


def _average_precision(
    targets: Sequence[dict[str, np.ndarray]],
    predictions: Sequence[dict[str, np.ndarray]],
    *,
    label_index: int | None,
    threshold: float,
    kind: OverlapKind,
    score_floor: float,
) -> float | None:
    positive_count = _ground_truth_count(targets, label_index)
    if positive_count == 0:
        return None
    ranked = _ranked_detections(
        predictions,
        label_index=label_index,
        score_floor=score_floor,
    )
    if not ranked:
        return 0.0
    true_positives, false_positives = _match_ranked(
        targets,
        ranked,
        threshold=threshold,
        kind=kind,
    )
    recall = np.cumsum(true_positives) / positive_count
    precision = np.cumsum(true_positives) / np.maximum(
        np.cumsum(true_positives) + np.cumsum(false_positives),
        1,
    )
    padded_recall = np.concatenate(([0.0], recall, [1.0]))
    padded_precision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(padded_precision) - 2, -1, -1):
        padded_precision[index] = max(padded_precision[index], padded_precision[index + 1])
    change_points = np.flatnonzero(padded_recall[1:] != padded_recall[:-1]) + 1
    return float(
        np.sum(
            (padded_recall[change_points] - padded_recall[change_points - 1])
            * padded_precision[change_points]
        )
    )


def _froc(
    targets: Sequence[dict[str, np.ndarray]],
    predictions: Sequence[dict[str, np.ndarray]],
    *,
    label_index: int | None,
    threshold: float,
    score_floor: float,
    points: Sequence[float],
) -> dict[str, float] | None:
    positive_count = _ground_truth_count(targets, label_index)
    if positive_count == 0:
        return None
    ranked = _ranked_detections(
        predictions,
        label_index=label_index,
        score_floor=score_floor,
    )
    if not ranked:
        return {str(point): 0.0 for point in points}
    true_positives, false_positives = _match_ranked(
        targets,
        ranked,
        threshold=threshold,
        kind="iou",
    )
    sensitivity = np.cumsum(true_positives) / positive_count
    false_positives_per_image = np.cumsum(false_positives) / len(targets)
    result: dict[str, float] = {}
    for point in points:
        eligible = sensitivity[false_positives_per_image <= point]
        result[str(point)] = float(eligible.max()) if eligible.size else 0.0
    return result


def _best_overlap_summary(
    targets: Sequence[dict[str, np.ndarray]],
    predictions: Sequence[dict[str, np.ndarray]],
    *,
    label_index: int | None,
    score_floor: float,
) -> dict[str, float | int | None]:
    best_iou: list[float] = []
    best_iobb: list[float] = []
    for image_index, target in enumerate(targets):
        prediction = predictions[image_index]
        for target_box, target_label in zip(target["boxes"], target["labels"], strict=True):
            integer_label = int(target_label)
            if label_index is not None and integer_label != label_index:
                continue
            candidates = (prediction["labels"] == integer_label) & (
                prediction["scores"] >= score_floor
            )
            candidate_boxes = prediction["boxes"][candidates]
            best_iou.append(max((box_iou(box, target_box) for box in candidate_boxes), default=0.0))
            best_iobb.append(
                max((box_iobb(box, target_box) for box in candidate_boxes), default=0.0)
            )
    if not best_iou:
        return {
            "ground_truth_box_count": 0,
            "mean_best_iou": None,
            "median_best_iou": None,
            "mean_best_iobb": None,
            "median_best_iobb": None,
            "iou_recall_at_0_5": None,
            "iobb_recall_at_0_5": None,
        }
    iou_array = np.asarray(best_iou)
    iobb_array = np.asarray(best_iobb)
    return {
        "ground_truth_box_count": len(best_iou),
        "mean_best_iou": float(iou_array.mean()),
        "median_best_iou": float(np.median(iou_array)),
        "mean_best_iobb": float(iobb_array.mean()),
        "median_best_iobb": float(np.median(iobb_array)),
        "iou_recall_at_0_5": float((iou_array >= 0.5).mean()),
        "iobb_recall_at_0_5": float((iobb_array >= 0.5).mean()),
    }


def calculate_detection_metrics(
    targets: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[str] = NIH_BBOX_LABELS,
    score_floor: float = 0.001,
    iou_thresholds: Sequence[float] = tuple(np.arange(0.5, 0.96, 0.05)),
    froc_points: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
) -> dict[str, Any]:
    """Calculate AP, FROC, IoU, and IoBB without mixing finding classes.

    ``mean_ap_50_95`` uses all-point interpolated AP at IoU thresholds 0.50
    through 0.95. It is COCO-style and AP-compatible, but is not labeled as an
    official COCO result because this evaluator does not implement COCO area and
    maximum-detection strata.
    """

    if not 0 <= score_floor <= 1:
        raise ValueError("score_floor must be in [0, 1].")
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("labels must be a non-empty unique sequence.")
    if not iou_thresholds or any(not 0 < threshold <= 1 for threshold in iou_thresholds):
        raise ValueError("IoU thresholds must be in (0, 1].")
    if not froc_points or any(point < 0 for point in froc_points):
        raise ValueError("FROC points must be nonnegative.")
    normalized_targets, normalized_predictions = _validate_records(
        targets,
        predictions,
        len(labels),
    )

    per_label: dict[str, Any] = {}
    macro_ap_by_threshold: dict[str, list[float]] = {
        f"{threshold:.2f}": [] for threshold in iou_thresholds
    }
    macro_iobb_ap50: list[float] = []
    for label_index, label in enumerate(labels, start=1):
        ap_by_iou: dict[str, float | None] = {}
        for threshold in iou_thresholds:
            key = f"{threshold:.2f}"
            ap = _average_precision(
                normalized_targets,
                normalized_predictions,
                label_index=label_index,
                threshold=float(threshold),
                kind="iou",
                score_floor=score_floor,
            )
            ap_by_iou[key] = ap
            if ap is not None:
                macro_ap_by_threshold[key].append(ap)
        iobb_ap50 = _average_precision(
            normalized_targets,
            normalized_predictions,
            label_index=label_index,
            threshold=0.5,
            kind="iobb",
            score_floor=score_floor,
        )
        if iobb_ap50 is not None:
            macro_iobb_ap50.append(iobb_ap50)
        label_predictions = sum(
            int(
                (
                    (prediction["labels"] == label_index) & (prediction["scores"] >= score_floor)
                ).sum()
            )
            for prediction in normalized_predictions
        )
        per_label[label] = {
            "label_index": label_index,
            "prediction_count": label_predictions,
            "ap_by_iou": ap_by_iou,
            "mean_ap_50_95": (
                float(np.mean([value for value in ap_by_iou.values() if value is not None]))
                if any(value is not None for value in ap_by_iou.values())
                else None
            ),
            "ap_iobb_50": iobb_ap50,
            "froc_sensitivity_at_fp_per_image": _froc(
                normalized_targets,
                normalized_predictions,
                label_index=label_index,
                threshold=0.5,
                score_floor=score_floor,
                points=froc_points,
            ),
            "best_class_matched_overlap": _best_overlap_summary(
                normalized_targets,
                normalized_predictions,
                label_index=label_index,
                score_floor=score_floor,
            ),
        }

    micro_ap_by_iou = {
        f"{threshold:.2f}": _average_precision(
            normalized_targets,
            normalized_predictions,
            label_index=None,
            threshold=float(threshold),
            kind="iou",
            score_floor=score_floor,
        )
        for threshold in iou_thresholds
    }
    macro_ap_values = [
        value for threshold_values in macro_ap_by_threshold.values() for value in threshold_values
    ]
    return {
        "schema_version": 1,
        "evaluator": "cxr_poc_class_matched_ap_froc_v1",
        "image_count": len(normalized_targets),
        "ground_truth_box_count": sum(len(target["boxes"]) for target in normalized_targets),
        "prediction_count_at_score_floor": sum(
            int((prediction["scores"] >= score_floor).sum())
            for prediction in normalized_predictions
        ),
        "score_floor": score_floor,
        "iou_thresholds": [float(threshold) for threshold in iou_thresholds],
        "froc_false_positives_per_image_points": [float(point) for point in froc_points],
        "macro": {
            "ap_by_iou": {
                threshold: (float(np.mean(values)) if values else None)
                for threshold, values in macro_ap_by_threshold.items()
            },
            "mean_ap_50_95": float(np.mean(macro_ap_values)) if macro_ap_values else None,
            "ap_iobb_50": (float(np.mean(macro_iobb_ap50)) if macro_iobb_ap50 else None),
        },
        "micro": {
            "ap_by_iou": micro_ap_by_iou,
            "mean_ap_50_95": float(np.mean(list(micro_ap_by_iou.values()))),
            "ap_iobb_50": _average_precision(
                normalized_targets,
                normalized_predictions,
                label_index=None,
                threshold=0.5,
                kind="iobb",
                score_floor=score_floor,
            ),
            "froc_sensitivity_at_fp_per_image": _froc(
                normalized_targets,
                normalized_predictions,
                label_index=None,
                threshold=0.5,
                score_floor=score_floor,
                points=froc_points,
            ),
            "best_class_matched_overlap": _best_overlap_summary(
                normalized_targets,
                normalized_predictions,
                label_index=None,
                score_floor=score_floor,
            ),
        },
        "per_label": per_label,
        "limitations": [
            "Class matching is mandatory; detections never match a different finding.",
            "NIH supplies boxes for only eight findings and a small annotated subset.",
            "This evaluator is AP-compatible but is not the official COCO evaluator.",
            "IoBB can reward small boxes contained within a larger reference box and must "
            "be read alongside IoU.",
            "FROC uses the selected NIH box-annotated image cohort, not a population-like "
            "mixture with a separately annotated normal-image cohort.",
        ],
    }
