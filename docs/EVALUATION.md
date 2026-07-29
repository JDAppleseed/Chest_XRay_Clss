# Frozen internal research results

> **Educational proof of concept. Not for clinical use.**

The repository now has frozen, checksummed internal results for both the
1024-pixel classifier and supervised detector research tracks. The older
224-pixel classifier is retained below as a directly comparable baseline. None
of these results are clinical validation, diagnostic performance claims, or
evidence that a model is suitable for patient care.

## Evaluated 1024-pixel classifier

The selected `densenet121-nih-1024-asl-v2` checkpoint was trained from
ImageNet initialization with a true 1024×1024 input, asymmetric multi-label
loss, conservative augmentation, differential learning rates, effective batch
size 32, mixed-precision CUDA, and validation macro AUPRC checkpoint selection.
Early stopping selected epoch 9 of 13 completed epochs.

The run reused the exact patient-isolated split and locked test set from the
224-pixel baseline:

- Train: 78,619 images / 21,563 patients.
- Validation: 17,263 images / 4,621 patients.
- Test: 16,238 images / 4,621 patients.
- Test thresholds: selected and frozen using validation predictions only.
- Test evaluation: performed after model and threshold finalization.
- Patient-cluster uncertainty: 1,000 bootstrap replicates, seed `20260729`.
- Manifest SHA-256:
  `ce879b99b3cd7bebb5825105c4bc654f52775f6f9dfa7788e846cc324f530c2a`.

### Locked-test classification results

| Metric | 224-pixel baseline | 1024-pixel run | 1024 patient-cluster 95% CI |
|---|---:|---:|---:|
| Macro AUROC | 0.828 | **0.838** | [0.826, 0.847] |
| Macro AUPRC | 0.225 | **0.249** | [0.236, 0.267] |
| Macro F1 | 0.288 | **0.309** | [0.293, 0.323] |
| Macro sensitivity | 0.369 | 0.356 | [0.336, 0.379] |
| Macro specificity | not recorded | 0.949 | [0.945, 0.952] |
| Macro balanced accuracy | not recorded | 0.652 | not bootstrapped |
| Macro Brier score | not recorded | 0.133 | [0.132, 0.135] |
| Micro AUROC | not recorded | 0.878 | [0.874, 0.882] |
| Micro AUPRC | not recorded | 0.309 | [0.297, 0.322] |
| Micro F1 | not recorded | 0.379 | [0.369, 0.389] |

Relative to the older run on the same locked split, macro AUPRC increased by
0.024 absolute (10.7% relative), macro AUROC by 0.010 (1.2%), and macro F1 by
0.021 (7.2%). Macro sensitivity decreased by 0.013, so the new run is not
uniformly better at every operating characteristic.

Label-wise accuracy was 0.926, but the mean label prevalence was only 0.050.
That accuracy is therefore dominated by negative instances and is not the
primary model-selection result. Exact-match sample accuracy was 0.441, Hamming
loss 0.074, LRAP 0.850, expected calibration error 0.297, and descriptive macro
sensitivity at ≥90% specificity was 0.568.

Per-label AUPRC ranged from 0.046 for Pneumonia to 0.526 for Effusion. The
locked test set contained only 15 positive Hernia instances; its AUPRC was
0.127 and F1 was 0.121. The complete ignored local report contains every
per-label discrimination, threshold, calibration, and bootstrap result.

### Exploratory internal subgroup and data-quality results

All 16,238 test images matched metadata. Three invalid or missing ages were
quarantined from age subgroup calculations without being removed from overall
metrics. Macro AUPRC was 0.263 for recorded female and 0.237 for recorded male
images; 0.255 for AP and 0.236 for PA images; and ranged from 0.240 to 0.258
across the four prespecified age groups. These differences are descriptive and
may reflect prevalence, label quality, acquisition, or site effects. They are
not causal fairness conclusions.

The model bundle manifest SHA-256 is
`6bf045c28a3e50004ac84a75e8a1ade0cbb5be1f02248e74f5ce2ce1db314be7`.
The serialized model SHA-256 is
`07bc678e1829cbe7e648b3e89a4784b18606d83f9174539213af338d72b66567`.
The immutable research-evaluation manifest SHA-256 is
`484b0cc07ce188c52817f73b6de21e627e9e63b4dfb5520f428dd70abe47d43e`.
Model files, patient-level predictions, images, and raw evaluation artifacts
remain ignored and are not published.

## Evaluated supervised 1024-pixel detector

The `retinanet-r50-fpn-1024-nihbbox-v1` track uses a RetinaNet ResNet50-FPN
trained only on the 984 supplied NIH boxes across 880 images and eight
findings. It reuses the classifier's patient split. Early stopping selected
epoch 8.

| Split/result | Images | Reference boxes | Macro AP50 | Macro mAP50–95 | Macro AP IoBB50 |
|---|---:|---:|---:|---:|---:|
| Validation | 147 | 162 | 0.096 | 0.046 | 0.122 |
| Locked test | 118 | 126 | 0.106 | 0.043 | 0.120 |

On the locked test subset, micro mean best class-matched IoU was 0.591 and
median best IoU was 0.645. Those oracle best-overlap diagnostics searched
35,331 retained candidates at the 0.001 score floor—about 299 per image—and
are not a deployable operating point. Micro FROC sensitivity was 0.159 at 1
false positive per image, 0.270 at 4, and 0.325 at 8. Cardiomegaly was the
strongest class (AP50 0.452; mAP50–95 0.190), while several classes remained
very weak. The detector is therefore a functional supervised research baseline,
not a high-performing or clinically validated localizer.

The localization manifest SHA-256 is
`59ef420ad21344375a8520ffaca668551ffd71f9890e382df1ef68a2afff5ba6`.
The frozen checkpoint SHA-256 is
`be2f36c5a664cd99ace67f4fb7fca7bf9e0a927261a0a1d8b5f319f5eba6c7d8`.
The generated demo preserves the 1024×1024 original and creates a separate
red-box overlay; CAM candidates remain distinct and are never relabeled as
supervised detections.

## Evaluated 224-pixel DenseNet baseline

These are the frozen results for the original `densenet121-full-v1` bundle.
They remain useful as a reproducible comparison point.

### Evaluation protocol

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

### Aggregate results

| Split | Images | Loss | Macro AUROC | Macro AUPRC | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 17,263 | 0.150513 | 0.824591 | 0.235426 | 0.263941 | 0.398107 | 0.308599 |
| Test | 16,238 | 0.146103 | 0.828096 | 0.225296 | 0.247242 | 0.368803 | 0.288081 |

Macro averaging gives each label equal weight. A strong AUROC can coexist with
low precision, AUPRC, or F1 when a label is rare. AUPRC and the label support
must therefore be considered alongside AUROC.

### Reserved-test results by label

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

### Reproducibility evidence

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
