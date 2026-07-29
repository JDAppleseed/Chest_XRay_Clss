# Versioned research evaluation suite

> **Educational research only. Not for clinical use.**

This suite turns per-image classifier outputs into immutable, checksummed
research artifacts. It reports discrimination, thresholded performance,
calibration, patient-cluster confidence intervals, data quality, and exploratory
NIH demographic/acquisition subgroups without treating label-wise accuracy as
the primary result.

## Evaluation contract

One prediction artifact represents exactly one model version, architecture,
exact serialized model/checkpoint artifact, source split manifest, label order,
and split. Its directory contains:

```text
predictions.csv
prediction_manifest.json
prediction_manifest.sha256
predictions.sha256
```

`predictions.csv` has one row per image and the following ordered columns:

```text
image_filename
patient_id
split
target_<label>       # repeated in the frozen label order
probability_<label>  # repeated in the frozen label order
```

The writer rejects duplicate images, empty patient identifiers, non-binary
targets, non-finite/out-of-range probabilities, mixed splits, and unsafe
filenames. Loading revalidates both sidecar hashes, the Pydantic manifest
contract, row/patient counts, and every table value.

Training or evaluation code can construct the artifact directly:

```python
from cxr_poc.evaluation.artifacts import (
    prediction_frame_from_arrays,
    write_prediction_artifact,
)

frame = prediction_frame_from_arrays(
    image_filenames=image_filenames,
    patient_ids=patient_ids,
    split="validation",
    targets=targets,
    probabilities=probabilities,
    labels=labels,
)
artifact = write_prediction_artifact(
    frame,
    "artifacts/predictions/model-v2-validation",
    labels=labels,
    model_version="model-v2",
    architecture="densenet121-1024",
    model_artifact_sha256=model_artifact_sha256,
    split="validation",
    source_manifest_sha256=manifest_sha256,
)
```

For an already prepared CSV:

```bash
python scripts/create_prediction_artifact.py \
  --input-csv artifacts/staging/validation_predictions.csv \
  --labels-json artifacts/runs/model-v2/labels.json \
  --output-dir artifacts/predictions/model-v2-validation \
  --model-version model-v2 \
  --architecture densenet121-1024 \
  --model-artifact-sha256 '<SHA-256 of the exact model/checkpoint used>' \
  --split validation \
  --source-manifest-sha256 '<64-character manifest SHA-256>'
```

All CLI outputs are restricted to ignored `artifacts/` paths. Prediction
artifacts can contain deidentified dataset keys and must not be committed.

## Running the suite

Thresholds must be selected on validation data, frozen, and then passed
unchanged to held-out or external evaluation:

```bash
python scripts/run_research_evaluation.py \
  --predictions artifacts/predictions/model-v2-test \
  --thresholds artifacts/runs/model-v2/thresholds.json \
  --metadata-csv data/raw/nih_chestxray14_full/Data_Entry_2017.csv \
  --output-root artifacts/evaluations \
  --bootstrap-replicates 1000 \
  --bootstrap-seed 20260729 \
  --confidence-level 0.95 \
  --calibration-bins 10
```

Do not derive thresholds on test data. Repeated model or threshold selection
against the existing test split converts it into development data; retain a new
locked final test set or external dataset for final claims.

Each run receives a content-derived ID such as `eval-a1b2c3d4e5f60718`.
The suite refuses to overwrite a run with the same identity. Its directory
contains:

```text
evaluation_manifest.json
evaluation_manifest.sha256
classification_metrics.json
bootstrap_confidence_intervals.json
calibration.json
data_quality.json
subgroup_metrics.json
demographic_age_quarantine.csv
report.md
artifact_index.json
```

`artifact_index.json` hashes every result file. The evaluation ID incorporates
the prediction artifact, frozen thresholds, metadata hash, bootstrap seed and
replicate count, calibration bins, confidence level, and subgroup support
rules. Changing one of those inputs creates a distinct evaluation.

Prediction and evaluation manifests use schema v2 and record
`model_artifact_sha256`, the SHA-256 of the exact serialized model or checkpoint
that produced the probabilities. Normal loading rejects legacy schema-v1
prediction artifacts without this value. A legacy artifact can be inspected
only by deliberately passing
`allow_legacy_without_model_provenance=True` to `load_prediction_artifact`;
such an artifact is unsuitable as input to a new research evaluation.

## Reported classification metrics

The complete machine-readable report includes:

- per-label AUROC, AUPRC, precision, sensitivity/recall, specificity, NPV, F1,
  label-wise accuracy, balanced accuracy, MCC, Youden J, Brier score, log loss,
  prevalence, predicted-positive rate, support, and confusion counts;
- macro averages that weight every finding equally;
- micro metrics over all label instances;
- exact-match, Hamming, sample F1/Jaccard, and ranking metrics;
- ten-bin overall and per-label calibration tables;
- per-label and macro sensitivity at 90% or greater specificity as a descriptive
  curve operating point;
- the frozen threshold and provenance for every label.

Macro AUPRC is the primary model-selection objective. Per-label performance and
calibration are guardrails. Accuracy is reported but not promoted because a
mostly-negative multilabel dataset can produce high label-wise accuracy while
positive-case precision and recall remain poor.

The threshold associated with sensitivity at 90% specificity is derived from
the evaluated curve only to describe separability. It must not replace the
validation-frozen operational threshold or be tuned repeatedly on a test set.

## Patient-cluster bootstrap

Confidence intervals use a nonparametric percentile bootstrap over patients.
For every replicate, patients are sampled with replacement and all images from
each selected patient remain together. This respects within-patient correlation
better than independently resampling images.

The bootstrap covers macro, micro, and per-label AUROC, AUPRC, F1, sensitivity,
specificity, and Brier score. Metrics that are undefined because a replicate
lacks a positive or negative class remain null and are counted as undefined;
they are never silently converted to zero.

For publication-quality analysis, increase the default 1,000 replicates to
5,000 or more after profiling. Always record the seed and patient count.

## Demographic and acquisition data quality

NIH `Patient Age`, `Patient Gender`, and `View Position` are joined by image
filename for evaluation only. They are not model inputs.

- Ages must be whole years from 0 through 120.
- Missing, nonnumeric, noninteger, and out-of-range ages are written to
  `demographic_age_quarantine.csv`.
- Quarantined images remain in overall classifier metrics but are excluded from
  age subgroup metrics.
- Sex is normalized to `female`, `male`, or `unknown`.
- View is normalized to `AP`, `PA`, or `unknown`.
- Metadata misses, patient-ID mismatches, unknown values, inconsistent recorded
  sex, and multiple recorded valid ages are counted in `data_quality.json`.

Exploratory subgroups are:

- age: under 18, 18–39, 40–64, and 65 or older;
- sex: female, male, and unknown;
- view: AP, PA, and unknown.

Groups below the configured image or patient minimum are marked
`insufficient_support` rather than assigned unstable metrics. Differences may
reflect prevalence, report-label noise, acquisition, or site effects and are
not causal fairness conclusions.

## External evaluation adapters

The repository includes no-download adapters for already-local CheXpert and
VinDr-CXR data. They never request credentials, access the network, copy source
images, or bundle source data. The output contains only relative paths,
deidentified dataset keys, targets/boxes, policy metadata, and hashes under an
ignored artifact directory.

### CheXpert classification boundary

The direct, conservative mapping is:

| CheXpert | NIH output |
|---|---|
| Atelectasis | Atelectasis |
| Cardiomegaly | Cardiomegaly |
| Consolidation | Consolidation |
| Edema | Edema |
| Pleural Effusion | Effusion |
| Pneumonia | Pneumonia |
| Pneumothorax | Pneumothorax |

Broader concepts such as `Lung Lesion`, `Lung Opacity`, and `Pleural Other` are
not silently equated with NIH Mass, Infiltration, or Pleural Thickening.

The default uncertain policy is `exclude_rows`: a row with `-1` for any mapped
label is excluded from the complete-case external cohort. Blank labels default
to negative, and both policies are frozen in the adapter manifest. Alternative
uncertain-as-positive or uncertain-as-negative runs receive distinct artifacts
and must be reported as sensitivity analyses rather than mixed together.

```bash
python scripts/prepare_chexpert_external.py \
  --csv /local/authorized/CheXpert-v1.0/valid.csv \
  --dataset-root /local/authorized \
  --output-dir artifacts/external/chexpert-validation-v1 \
  --split external_validation \
  --uncertain-policy exclude_rows \
  --missing-policy negative
```

`--dataset-root` is the directory against which each CSV `Path` resolves. The
adapter keeps only frontal views, parses the CheXpert patient component from
the relative path, and verifies local image availability by default.

Run inference over `image_rel_path`, add `probability_<NIH output>` columns, and
pass the resulting table through `write_prediction_artifact` with
`split="external_validation"` or `split="external_test"`. Apply the unchanged
validation-frozen 14-label NIH threshold file to the seven-label CheXpert
artifact with the explicit projection policy:

```bash
python scripts/run_research_evaluation.py \
  --predictions artifacts/predictions/model-v2-chexpert-validation \
  --thresholds artifacts/runs/model-v2/thresholds.json \
  --threshold-projection nih-chestxray14 \
  --output-root artifacts/evaluations
```

Strict exact-key matching remains the default. `nih-chestxray14` is accepted
only for `external_validation` or `external_test` prediction artifacts. It
projects thresholds into the prediction artifact's ordered label subset,
requires every artifact label, validates all supplied threshold values, and
ignores extras only when they are documented NIH ChestX-ray14 outputs. Missing
artifact labels, unknown artifact labels, and unknown threshold keys fail
closed. The resulting evaluation manifest contains only the thresholds actually
applied and retains their authoritative order in `label_order`.

### VinDr-CXR localization boundary

The VinDr adapter maps only directly compatible box labels:

```text
Atelectasis, Cardiomegaly, Consolidation, Edema, Emphysema,
Infiltration, Pleural effusion, Pleural thickening, Pneumothorax,
Pulmonary fibrosis
```

`Pleural effusion` maps to `Effusion`, `Pleural thickening` to
`Pleural_Thickening`, and `Pulmonary fibrosis` to `Fibrosis`.
The combined `Nodule/Mass` category is deliberately excluded because it cannot
be split honestly into the two NIH outputs.

```bash
python scripts/prepare_vindr_external.py \
  --annotations-csv /local/authorized/vindr/annotations_test.csv \
  --images-dir /local/authorized/vindr/test \
  --output-dir artifacts/external/vindr-test-v1 \
  --split external_test \
  --image-extension .dicom
```

Every radiologist box is preserved with its annotator ID; the adapter performs
no unreported box fusion. Box coordinates must be finite, nonnegative, and
ordered. Image dimensions still need to be validated by the detector input
pipeline after DICOM decoding.

Public VinDr annotation tables may not provide a patient identifier. In that
case the contract explicitly records
`patient_isolation_status=unverifiable_source_has_no_patient_id`; image IDs are
never misrepresented as patients. A local `image_id,patient_id` map may be
provided only when its provenance and the dataset agreement permit use:

```bash
python scripts/prepare_vindr_external.py ... \
  --patient-map-csv /local/authorized/vindr/patient_map.csv
```

For adapters with genuine patient IDs, validate disjoint external splits before
evaluation:

```python
from cxr_poc.evaluation.external import assert_external_patient_isolation

assert_external_patient_isolation(external_validation, external_test)
```

The check fails on any overlap and refuses to claim isolation when patient IDs
are unavailable.

Keep the original dataset license/DUA, label mapping, uncertain-label policy,
patient grouping, site identity, and source manifest hash in the run
documentation. Never tune against an external test set and continue calling it
external validation.
