# Local system architecture

> **Educational research system. Not for clinical use.**

This is a local-first chest X-ray research and synthetic clinician-review
system. Local execution improves control over data movement and availability; it
does not make a model clinically validated or suitable for autonomous use.

## Implemented topology

```text
Verified NIH inputs
    ├─ patient-isolated, checksummed classification manifest
    │    └─ 14-label classifier registry
    │         ├─ DenseNet-121 / ConvNeXt-Tiny / Swin V2-T / EfficientNet V2-S
    │         ├─ retained 1024×1024 input
    │         ├─ Apple MPS or CUDA
    │         └─ checksummed bundle + immutable per-image predictions
    │
    └─ supplied NIH bounding boxes + the same patient split
         └─ 8-label RetinaNet ResNet50-FPN at 1024×1024
              └─ checksummed checkpoint + separate red-box overlay

Immutable predictions
    └─ discrimination, threshold, calibration, bootstrap, subgroup,
       data-quality, and external-adapter evaluation artifacts

Verified classifier bundle
    └─ synthetic SQLite workflow + append-only review
         ├─ bounded, source-linked persisted draft
         ├─ explicit human approval gate
         └─ isolated loopback-Ollama professional research chat
```

The public repository ships no model files. A completed local research round
now provides frozen, checksummed validation and held-out results for the
1024-pixel DenseNet-121 classifier and RetinaNet detector. The guided demo may
still use the older 224-pixel bundle until the operator explicitly installs the
new ignored local bundle.

## High-resolution classifier

The classifier transform decodes a source radiograph, converts it to three
channels, and directly resizes to the configured 1024×1024 tensor. There is no
pre-backbone 224-pixel bottleneck. Each supported architecture then performs its
native hierarchical striding/pooling, retaining multi-scale internal features
without pretending that every layer operates at full spatial resolution.

The default high-resolution profile uses:

- DenseNet-121 with ImageNet initialization and 0.2 classifier dropout;
- asymmetric multi-label loss for the strongly imbalanced labels;
- conservative rotation, translation, scale, brightness, and contrast
  augmentation, with horizontal flips prohibited;
- separate backbone/head learning rates, AdamW, gradient accumulation, learning
  rate reduction, and early stopping;
- validation macro AUPRC for checkpoint selection; and
- full precision on Apple MPS locally or mixed precision on CUDA.

DenseNet-121 is the default experiment, not a hard-coded system limit. The same
training, checkpoint, finalization, and inference contracts support
ConvNeXt-Tiny, Swin V2-T, and EfficientNet V2-S.

## Evaluation contract

The evaluation implementation can generate:

- per-label AUROC, AUPRC, precision/PPV, sensitivity, specificity, NPV, F1,
  accuracy, balanced accuracy, MCC, Youden J, Brier score, and log loss;
- macro, micro, sample-level, exact-match, Hamming, and ranking aggregates;
- reliability bins, expected and maximum calibration error;
- descriptive sensitivity at 90% or greater specificity without replacing the
  validation-frozen operational threshold;
- nonparametric patient-cluster bootstrap confidence intervals;
- age, recorded sex, and AP/PA acquisition subgroup reports with support gates;
- invalid-age quarantine and cross-split patient-leakage checks; and
- content-addressed Markdown/JSON reports plus no-download CheXpert and VinDr
  preparation adapters.

Accuracy is included but must not be used alone because mostly-negative
multilabel data can look accurate while positive-case precision and sensitivity
remain poor. Undefined class-conditional rates remain `null`.

Validation and held-out metric files give `loss` one stable meaning:
`mean_binary_cross_entropy`, computed identically from probabilities on both
splits. The separately named `optimization_loss` records the configured
training objective (for example, asymmetric loss), so unlike objectives are
never compared under one unlabeled number.

Finalization is fail-closed: the supplied configuration must exactly match the
run copy, and its configuration, training, manifest, model, and preprocessing
hashes must agree with the selected checkpoint before the test split is read.
The resulting bundle binds the exact serialized model SHA-256 and every
test-prediction artifact file into its top-level integrity manifest.

The adapters do not download, license, or validate external datasets. Preparing
an adapter artifact is not external validation; inference and a prespecified
evaluation still have to be completed on locally authorized data.

## Localization contract

Two visually similar but scientifically distinct localization paths exist:

1. DenseNet class-activation candidates are weakly supervised, coarse, and
   explicitly marked `unvalidated_candidate`.
2. RetinaNet is a supervised detector trained only against supplied NIH boxes.

The verified localization manifest contains 984 boxes across 880 images and 726
patients. It reuses the classification patient split: 615 training, 147
validation, and 118 test images. The source label `Infiltrate` maps to
`Infiltration`; supervision is limited to Atelectasis, Cardiomegaly, Effusion,
Infiltration, Mass, Nodule, Pneumonia, and Pneumothorax. No pseudo-boxes are
created for the other six classifier labels, and a missing box is not treated as
proof of absence.

RetinaNet keeps its input transform fixed at 1024 pixels and uses a ResNet50
feature pyramid. Checkpoint selection uses validation macro AP across IoU
0.50–0.95. The evaluator reports class-matched AP, IoU, IoBB, and FROC. It is an
AP-compatible native evaluator, not the official COCO evaluator, and FROC on the
selected box-annotated cohort is not a population false-positive estimate.

The guided demo always preserves the source image. CAM overlays are separate
derived files. Supplying an explicit detector checkpoint creates another
distinct red RetinaNet overlay plus provenance JSON and a SHA-256 sidecar under
`artifacts/local_demo/supervised_localization/`. Detector artifacts are not
written into workflow database records.

A frozen internal detector result now establishes macro AP50 0.106 and
mAP50–95 0.043 on 118 selected NIH box-test images. These weak measurements
establish a supervised research baseline only. The completed 1024 MPS
forward/backward and inference smoke checks separately establish local runtime
compatibility, not additional localization accuracy.

## Local language-model planes

Ollama runs on `http://127.0.0.1:11434` by default. Non-loopback endpoints are
rejected. Select an installed model explicitly:

```bash
ollama list
OLLAMA_MODEL='<installed-model>' python scripts/cxr_cli.py llm-status
```

Persisted drafts are schema validated and carry a deterministic, application-
built claim ledger linking patient-specific statements to the exact synthetic
record fields. A separate opt-in professional chat copies that evidence into an
in-memory, tool-free Ollama session. Its prose is intentionally free-form, but
it has no database, approval, patient-message, web, shell, or contact capability.
History is discarded by default.

## Remaining evidence and deployment gates

The first frozen high-resolution classifier and detector experiments, locked
internal test evaluations, classifier calibration, and patient-cluster
confidence intervals are complete. Remaining gates are:

1. Add localization confidence intervals, an official COCO cross-check, and a
   population-like normal-image false-positive cohort.
2. Run independent external classification and localization validation on
   appropriately licensed data without tuning to those test sets.
3. Add image-quality, out-of-distribution, abstention, DICOM, and laterality
   controls.
4. Conduct prospective human-factors and workflow evaluation.
5. Add authentication, authorization, encryption, audit, retention, monitoring,
   and formal clinical/regulatory risk management before any real-data use.
