# Local system architecture

> **Educational research system. Not for clinical use.**

The project is evolving into a local-first chest X-ray research and
clinician-review system. Local execution improves privacy and availability, but
it does not make the model clinically validated or suitable for autonomous use.

## Current local runtime

```text
Chest X-ray
    │
    ├─ checksummed PyTorch DenseNet-121
    │    └─ Apple MPS on supported Macs
    │
    ├─ 14-label probabilities + frozen thresholds
    │    └─ weakly supervised CAM bounding-box candidates
    │
    ├─ synthetic SQLite workflow + append-only review
    │
    └─ loopback-only Ollama
         └─ Pydantic-validated drafts and approval-gated messages
```

Ollama runs on `http://127.0.0.1:11434` by default. Non-loopback endpoints are
rejected so synthetic case context cannot be redirected to another host through
configuration. Select an installed model explicitly:

```bash
ollama list
OLLAMA_MODEL='<installed-model>' python scripts/cxr_cli.py llm-status
```

The classifier remains PyTorch-native. `device: auto` selects CUDA, Apple MPS,
or CPU in that order. On Apple Silicon, MPS uses the Metal backend without
requiring checkpoint conversion or a second model implementation.

Benchmark the current verified backend end to end:

```bash
python scripts/benchmark_local_inference.py \
  --image data/raw/images/example.png \
  --device mps \
  --output artifacts/benchmarks/mps.json
```

The report includes decode, preprocessing, classification, and CAM localization
latency, throughput, active backend, and non-identifying runtime versions. It
never records hostnames, usernames, serial numbers, or hardware UUIDs.

## Evaluation contract

Validation and frozen-threshold test reports now include:

- AUROC, AUPRC, precision/PPV, recall/sensitivity, specificity, NPV, and F1
- accuracy, balanced accuracy, MCC, Youden's J, prevalence, and predicted rate
- true/false positive and true/false negative counts
- Brier score, binary log loss, and ten-bin expected calibration error
- macro and micro aggregates
- exact-match and Hamming accuracy/loss
- sample-averaged precision, recall, F1, and Jaccard
- label cardinality, ranking average precision, and ranking loss

Accuracy is reported but must not be used alone because the labels are highly
imbalanced. Undefined class-conditional rates remain `null` instead of being
invented.

## Localization contract

The existing DenseNet can produce coarse class-activation maps because its final
linear classifier operates on globally pooled convolutional features. For each
threshold-positive label, the system may return a rectangular candidate around
high activation.

Every candidate is explicitly marked:

```text
method=weakly_supervised_cam
validation_status=unvalidated_candidate
coordinate_space=original_image_pixels
```

These candidates are not lesion detections, segmentations, or explanations of
model correctness. Before reporting localization performance, evaluate only
against the NIH bounding-box subset using label-matched IoU and IoBB at
predeclared thresholds. Do not tune on the final localization test subset.

The guided demo retains the original X-ray and, when candidates exist, creates
a separate ignored PNG containing red boxes, labels, probabilities, and an
unvalidated-CAM warning. Derived overlays are stored under
`artifacts/local_demo/overlays/` and are never written over source images.

## Required next gates

1. Import and validate the NIH bounding-box annotations with an independent
   localization split.
2. Render persisted localization candidates as optional derived overlays.
3. Report per-label IoU/IoBB success rates and confidence intervals.
4. Extend CPU/MPS benchmarks with peak memory and sustained-load measurements.
5. Add image-quality, view-position, out-of-distribution, and abstention gates.
6. Validate on an external dataset and conduct subgroup/error analysis.
7. Add authentication, authorization, encryption, audit, retention, and formal
   clinical/regulatory risk management before any real-data deployment.
