# Supervised 1024-pixel localization research track

> Educational research software only. Not for diagnosis, treatment, or clinical
> deployment.

This track is separate from the weakly supervised CAM overlay. It trains a real
RetinaNet ResNet50-FPN detector against the boxes supplied in the NIH
`BBox_List_2017.csv` file. The detector is limited to the eight findings that
actually have box supervision:

1. Atelectasis
2. Cardiomegaly
3. Effusion
4. Infiltration (`Infiltrate` in the source box CSV)
5. Mass
6. Nodule
7. Pneumonia
8. Pneumothorax

The other six classifier findings do not receive pseudo-boxes. Absence of a box
is not interpreted as proof that a finding is absent.

## Why 1024 and FPN

The input contract retains the NIH PNGs at 1024×1024. RetinaNet's ResNet50
backbone supplies a feature pyramid rather than adding an extra early max-pooling
stage. This preserves multi-scale feature maps for smaller findings while still
providing lower-resolution semantic maps. The model's built-in normalization and
resize transform is fixed to a 1024-pixel minimum and maximum, so a conforming
NIH image is not downsampled before the backbone.

## Build the annotation contract

The local profile expects the complete ignored NIH package and the existing full
classification split:

```bash
python scripts/build_localization_manifest.py \
  --config configs/localization_1024.yaml
```

The importer:

- verifies both checksum sidecars for the classification manifest;
- reuses its patient-level train/validation/test assignment;
- verifies patient IDs and image-level labels against `Data_Entry_2017.csv`;
- maps `Infiltrate` to the classifier vocabulary's `Infiltration`;
- converts source `(x, y, width, height)` values to `(x_min, y_min, x_max, y_max)`;
- opens every annotated image and verifies 1024×1024 dimensions;
- rejects missing, ambiguous, invalid, duplicate, unsupported, or out-of-bounds data;
- writes a versioned CSV, metadata record, and SHA-256 sidecar under the ignored
  `data/localization_manifests/` directory.

Changing source data, split assignments, label order, coordinate policy, or
annotation semantics requires a new manifest version.

## Train

Local MPS training is supported for bounded experiments:

```bash
python scripts/train_bbox_detector.py \
  --config configs/localization_1024.yaml
```

The CUDA profile uses persistent RunPod paths:

```bash
python scripts/build_localization_manifest.py \
  --config configs/localization_1024_runpod.yaml

python scripts/train_bbox_detector.py \
  --config configs/localization_1024_runpod.yaml
```

Training reads only `train` and `validation`. Checkpoints are selected by
validation macro mAP across IoU 0.50:0.95. Every checkpoint has a SHA-256 sidecar
and embeds architecture, label order, input size, model version, epoch, and
localization-manifest checksum. The test split is not constructed by the training
function.

The supplied profile is a research starting point, not a claim that its
hyperparameters are optimal. With only 984 supplied boxes over 880 images,
patient-level validation is noisy. Do not compensate by repeatedly inspecting
the locked test set.

## Evaluate

Validation can be evaluated repeatedly while developing:

```bash
python scripts/evaluate_bbox_detector.py \
  --config configs/localization_1024.yaml \
  --checkpoint artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --split validation \
  --output artifacts/localization/validation_report.json
```

After the model, score policy, and all architecture decisions are frozen, perform
the locked test evaluation once:

```bash
python scripts/evaluate_bbox_detector.py \
  --config configs/localization_1024.yaml \
  --checkpoint artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --split test \
  --acknowledge-locked-test \
  --output artifacts/localization/test_report.json
```

Reports include:

- class-matched AP at IoU thresholds 0.50 through 0.95;
- macro and micro AP50 and COCO-style, AP-compatible mAP 50:95;
- AP using IoBB 0.50;
- FROC sensitivity at 0.25, 0.5, 1, 2, 4, and 8 false positives per image;
- best class-matched IoU and IoBB summaries for every reference box;
- per-finding counts and metrics.

This is an AP-compatible native evaluator, not the official COCO evaluator. IoBB
can reward a small detected region contained inside a larger reference box and
must always be read beside IoU. FROC is measured on the selected box-annotated
cohort, not on a population-like mixture containing a separately annotated
normal-image cohort, so its false-positive rates are not deployment estimates.

## Inference and red-box overlay

After a checkpoint has actually been trained:

```bash
python scripts/run_bbox_detector.py \
  --checkpoint artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --image data/raw/nih_chestxray14_full/images_001/images/00000001_000.png \
  --device mps \
  --score-threshold 0.25 \
  --output-json artifacts/localization/example_detection.json \
  --overlay artifacts/localization/example_detection_overlay.png
```

The JSON omits absolute input paths and records the input image basename and
SHA-256 instead. The optional second image draws trained candidates in red and
adds a visible research-only warning. Keep the untouched source image beside the
overlay.

The main guided demo and `predict` command keep this detector opt-in:

```bash
python scripts/cxr_cli.py demo \
  --patient-key SYN-000004 \
  --device mps \
  --detector-checkpoint \
    artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --detector-device mps \
  --detector-score-threshold 0.25
```

With the explicit checkpoint option, the guided demo presents the untouched
original, the existing CAM overlay when available, and a distinct RetinaNet
red-box overlay. Detector JSON, its SHA-256 sidecar, and the overlay are written
under ignored `artifacts/local_demo/supervised_localization/`. These files are
not inserted into the workflow database and cannot affect review, approval, or
patient-message records. Without `--detector-checkpoint`, no detector is loaded
or run.

## Required interpretation

- A checkpoint existing does not establish useful localization accuracy.
- Validation and locked-test reports must be generated before quoting accuracy.
- The first frozen internal run reached locked-test macro AP50 0.106 and
  mAP50–95 0.043; see [EVALUATION.md](EVALUATION.md). This is a weak research
  baseline, not clinical localization performance.
- The NIH boxes cover a small, selected subset and only eight findings.
- CAM boxes remain explicitly weakly supervised and must never be presented as
  RetinaNet detections.
- Neither source has clinical deployment validation, external-site validation,
  image-quality rejection, or prospective workflow evidence.
