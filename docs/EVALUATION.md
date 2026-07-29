# Evaluated 224-pixel DenseNet baseline

> **Educational proof of concept. Not for clinical use.**

These are the frozen results for the original `densenet121-full-v1` bundle, not
results for the new 1024-pixel classifier or supervised detector. They
demonstrate a reproducible research pipeline; they are not clinical validation,
diagnostic performance claims, or evidence that the model is suitable for
patient care.

## Evaluation protocol

- Dataset: NIH ChestX-ray14, 112,120 frontal images from 30,805 patients.
- Architecture: ImageNet-pretrained DenseNet-121 with fourteen sigmoid outputs.
- Split unit: patient, with no patient shared across train, validation, or test.
- Train: 78,619 images / 21,563 patients.
- Validation: 17,263 images / 4,621 patients.
- Test: 16,238 images / 4,621 patients.
- Checkpoint selection: validation loss only; epoch 2 selected.
- Threshold selection: one F1-maximizing threshold per label from validation only.
- Test use: exactly once after the checkpoint and thresholds were frozen.
- Manifest SHA-256:
  `ce879b99b3cd7bebb5825105c4bc654f52775f6f9dfa7788e846cc324f530c2a`.
- Model version: `densenet121-full-v1`.

The training manifest records `training_phase_test_split_evaluated=false` and
`final_test_evaluated_after_threshold_freeze=true`. Every test metric records
`threshold_source=validation_frozen`.

## Aggregate results

| Split | Images | Loss | Macro AUROC | Macro AUPRC | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 17,263 | 0.150513 | 0.824591 | 0.235426 | 0.263941 | 0.398107 | 0.308599 |
| Test | 16,238 | 0.146103 | 0.828096 | 0.225296 | 0.247242 | 0.368803 | 0.288081 |

Macro averaging gives each label equal weight. A strong AUROC can coexist with
low precision, AUPRC, or F1 when a label is rare. AUPRC and the label support
must therefore be considered alongside AUROC.

## Reserved-test results by label

| Label | Positive support | AUROC | AUPRC | Precision | Recall | F1 | Frozen threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Atelectasis | 1,698 | 0.822 | 0.372 | 0.321 | 0.605 | 0.420 | 0.180 |
| Cardiomegaly | 417 | 0.889 | 0.255 | 0.280 | 0.384 | 0.324 | 0.185 |
| Effusion | 1,823 | 0.885 | 0.512 | 0.469 | 0.617 | 0.532 | 0.294 |
| Infiltration | 2,817 | 0.707 | 0.329 | 0.332 | 0.479 | 0.392 | 0.252 |
| Mass | 839 | 0.843 | 0.296 | 0.379 | 0.389 | 0.384 | 0.283 |
| Nodule | 874 | 0.766 | 0.237 | 0.262 | 0.382 | 0.311 | 0.118 |
| Pneumonia | 211 | 0.768 | 0.052 | 0.077 | 0.284 | 0.122 | 0.053 |
| Pneumothorax | 727 | 0.839 | 0.262 | 0.301 | 0.395 | 0.342 | 0.172 |
| Consolidation | 663 | 0.802 | 0.139 | 0.153 | 0.422 | 0.225 | 0.136 |
| Edema | 345 | 0.895 | 0.193 | 0.226 | 0.330 | 0.268 | 0.152 |
| Emphysema | 310 | 0.892 | 0.261 | 0.373 | 0.300 | 0.333 | 0.198 |
| Fibrosis | 236 | 0.809 | 0.083 | 0.124 | 0.199 | 0.153 | 0.049 |
| Pleural_Thickening | 484 | 0.800 | 0.133 | 0.138 | 0.310 | 0.191 | 0.091 |
| Hernia | 15 | 0.876 | 0.030 | 0.027 | 0.067 | 0.038 | 0.018 |

The very small Hernia support and weak AUPRC/F1 for several rare labels make
clear why this model is unsuitable for clinical use. Thresholds are statistical
operating points selected on validation data; low thresholds do not indicate
severity and must not be read as diagnostic cutoffs.

## Reproducibility evidence

The complete local bundle contains:

```text
model.pt
config.yaml
labels.json
thresholds.json
validation_metrics.json
test_metrics.json
environment.txt
training_manifest.json
```

`bundle_manifest.json` hashes every required file. Its SHA-256 is
`f9874c688ffef4f30e2f82bbf0e64997cc4f39bd303884c430c72b6c5f7cf5b8`.
The final RunPod snapshot copied off the Pod has SHA-256
`963d28b9c758bf3604b9a2433e7657047ea3a448dfb64594e7a69c5492427a3e`.

Run a fresh local artifact and workflow audit with:

```bash
python scripts/verify_demo_readiness.py \
  --config configs/local_demo.yaml \
  --device cpu \
  --output artifacts/demo-readiness.json
```

The command re-hashes the bundle, strictly loads the DenseNet state, validates
all per-label metrics and threshold provenance, inspects the database safety
records, and verifies a completed approval-gated workflow.
