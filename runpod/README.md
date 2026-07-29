# Reproducible RunPod workflow

> **Educational proof of concept. Not for clinical use.**

This runbook defines a reproducible single-GPU RunPod training workflow. Cloud
resources are never created by the repository. Review current pricing,
availability, storage requirements, and termination settings before starting any
paid resource.

## Mandatory $50 budget guard

`configs/highres_runpod.yaml` is fail-closed at a total approved cap of USD
$50.00. It reserves $5.00 for persistent storage and operational overhead, rounds
compute conservatively to the configured billing interval, and removes a
five-minute shutdown buffer before calculating the training deadline. A separate
24-hour session ceiling matches the Pod auto-termination ceiling; the smaller of
the cost-derived and session-derived limits wins. The GPU hourly rate is
deliberately not stored in the repository because pricing changes. The operator
must verify the exact GPU/region rate in RunPod no more than 24 hours before each
guarded launch and enter all spend already accrued within this $50 round.

First create a plan. This performs no training and no cloud mutation:

```bash
python scripts/runpod_budget_guard.py \
  --config configs/highres_runpod.yaml \
  --gpu-hourly-rate-usd '<CURRENT_RUNPOD_GPU_RATE>' \
  --accrued-cost-usd '<CURRENT_ROUND_SPEND>' \
  --gpu-rate-checked-at-utc '<ISO_8601_UTC_TIMESTAMP>' \
  --gpu-rate-source 'RunPod console: exact GPU and region' \
  --report artifacts/runpod/highres-budget-plan.json \
  --plan-only
```

The guard supervises one foreground subprocess. The safest topology is to run it
on the authenticated operator machine around one foreground SSH command that
performs every paid remote phase. Sending `SIGINT`, escalating to `SIGTERM` and
then `SIGKILL` if needed, **does not stop Pod billing**. The guard therefore
refuses to start unless an absolute executable termination hook is supplied.
That local hook must verify the exact Pod ID/name, call `runpodctl pod delete`,
and poll until the Pod is absent. It should rely on the operator machine's
existing authenticated configuration, contain no API key, and be tested before
the paid run.

The guarded launch form is:

```bash
python scripts/runpod_budget_guard.py \
  --config configs/highres_runpod.yaml \
  --gpu-hourly-rate-usd '<CURRENT_RUNPOD_GPU_RATE>' \
  --accrued-cost-usd '<CURRENT_ROUND_SPEND>' \
  --gpu-rate-checked-at-utc '<ISO_8601_UTC_TIMESTAMP>' \
  --gpu-rate-source 'RunPod console: exact GPU and region' \
  --report artifacts/runpod/highres-cost-report.json \
  --termination-hook /absolute/path/to/operator-reviewed-terminate-pod-hook \
  --termination-hook-arg '<POD_ID>' \
  --termination-hook-arg '<EXPECTED_POD_NAME>' \
  -- /usr/bin/ssh '<STRICT_FOREGROUND_SSH_ARGUMENTS>' \
     '<REMOTE_BOOTSTRAP_PREFLIGHT_SMOKE_TRAIN_AND_SNAPSHOT_COMMAND>'
```

No RunPod API implementation or secret is included in this public repository.
Accrued cost must be an explicit nonnegative amount; it is subtracted before the
$5 reserve and is persisted without ancillary billing details. If accrued cost
plus reserve exhausts the cap, the guard refuses to plan or train. The hook's
successful exit only means that the hook completed; the guard cannot
verify from inside the Pod that provider billing actually stopped. Confirm Pod
state and the invoice independently. The JSON cost report records the configured
cap, supplied rate, conservative deadline, observed rounded cost, signal
escalation, and hook result without recording the training command, hook path, or
rate-source text.

Keep checkpoints and reports on the `/workspace` network volume. Automatic Pod
termination can happen before an interactive snapshot is possible. Retain the
network volume, attach it to a maintenance Pod if necessary, then run
`scripts/snapshot_training_run.py`, copy the verified archive off RunPod, and
verify its checksum before deleting storage. The budget guard never deletes a
volume.

## Prepared runtime contract

`runtime.yaml` pins the exact RunPod image reference, including its immutable
Docker digest:

```text
runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
@sha256:61a4aafb0094cd773f11eefa378929d5a687bd775febeb78eac62fc824141fb5
```

Despite the image tag, its immutable digest was verified on RunPod to provide
Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, and CUDA 12.4. The runtime
contract checks the observed package versions rather than inferring them from the
tag.
`requirements-runpod.lock` pins the remaining Python environment. The preflight
rejects a different Python, PyTorch, torchvision, image reference, requirements
checksum, storage layout, or unavailable CUDA device.

Do not substitute `latest`. If this image becomes unavailable, update the image,
lock, preflight expectations, and verification record together before launching a
Pod.

## Operational constraints

Use a single compatible GPU, keep all data and outputs on persistent storage,
upload source directly rather than committing generated archives, and copy a
verified final snapshot off the service before terminating storage.

Never put API keys, Kaggle credentials, SSH private keys, or other secrets in the
repository, template, command history, screenshots, or logs. Use RunPod's secret
or connection mechanisms if authentication becomes necessary.

## Pod/template settings

When resource creation is approved, configure:

- Compute type: NVIDIA GPU, one GPU only.
- Container image: the exact digest-pinned reference above.
- Network volume: attach during Pod creation and mount at `/workspace`.
- Provider auto-termination: set an absolute `--terminate-after` no later than
  24 hours after Pod creation, then verify the returned Pod contains that
  timestamp. This independent backstop starts at billing creation time, whereas
  the local guard starts when its child process launches.
- Container environment:
  `CXR_CONTAINER_IMAGE=<the exact digest-pinned reference above>`.
- Optional persistent cache environment:
  `TORCH_HOME=/workspace/cache/torch` and `PIP_CACHE_DIR=/workspace/cache/pip`.
- SSH access as needed for VS Code; JupyterLab is not required for training.
- Keep the container start command supplied by the official image.

Immediately after creation, inspect the returned Pod and fail closed unless its
name/ID, one-GPU count, GPU model, Secure Cloud type, data center, current hourly
rate, exact image digest, network-volume ID/mount, and auto-termination timestamp
all match the approved plan. If creation reports an error, query by the unique
requested name before retrying so a partially created Pod is not duplicated.

A network volume is preferred because it is independent of the Pod and remains
available after Pod termination. An ordinary volume disk survives stop/restart but
is deleted when its Pod is terminated.

## Persistent layout

All material work stays beneath `/workspace`:

```text
/workspace/
├── chest-xray14/                 Full Kaggle metadata and 12 image directories
├── chest-xray-cds-poc/           Project, manifests, logs, and checkpoints
│   ├── .venv-runpod/
│   ├── manifests/
│   └── artifacts/
├── cache/
│   ├── pip/
│   └── torch/
└── backups/                      Verified run snapshots
```

Do not place datasets, checkpoints, logs, manifests, or the virtual environment on
the ephemeral container disk.

## Bootstrap and environment preflight

After the exact reviewed commit exists at the path above, the guarded foreground
SSH sequence runs:

```bash
cd /workspace/chest-xray-cds-poc
test "$(git rev-parse HEAD)" = '<REVIEWED_AND_PUSHED_COMMIT_SHA>'
export CXR_CONTAINER_IMAGE='runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04@sha256:61a4aafb0094cd773f11eefa378929d5a687bd775febeb78eac62fc824141fb5'
export CXR_PROJECT_DIR="$PWD"
export CXR_PREFLIGHT_CONFIG="$PWD/configs/highres_runpod.yaml"
bash runpod/bootstrap.sh
```

The bootstrap uses a persistent virtual environment with the base image's CUDA
PyTorch packages, installs the exact non-PyTorch lock, verifies every locked
distribution and version independently of unrelated base-image packages, and
saves `artifacts/runpod/environment-preflight.json`. It fails if Git, CUDA, or
the expected runtime is unavailable. `tmux` is intentionally not required:
every paid phase remains attached to the foreground process supervised by the
budget guard.

## Download and validate the full dataset

These are paid remote operations. Run them inside the same foreground SSH child
supervised by the budget guard. Do not detach them with `tmux`; a detached
process would outlive the guard's child. If any setup was intentionally completed
before the guard, refresh accrued spend before continuing.

```bash
cd /workspace/chest-xray-cds-poc
source .venv-runpod/bin/activate
export TORCH_HOME=/workspace/cache/torch
export PIP_CACHE_DIR=/workspace/cache/pip
python scripts/download_runpod_dataset.py
python scripts/build_manifest.py --config configs/full_train.yaml
python scripts/runpod_preflight.py \
  --phase training \
  --report artifacts/runpod/training-preflight.json
```

The full preflight requires exactly 112,120 unique image files, 30,805 unique
patient IDs, the pinned metadata checksum, a checksummed all-image manifest,
the locally audited manifest checksum
`ce879b99b3cd7bebb5825105c4bc654f52775f6f9dfa7788e846cc324f530c2a`,
patient isolation, and withheld test statistics. A failed preflight blocks both
GPU smoke and full training.

## Required CUDA smoke run

After the complete preflight passes, run only the bounded two-batch CUDA smoke
inside the same guarded foreground sequence:

```bash
cd /workspace/chest-xray-cds-poc
source .venv-runpod/bin/activate
export TORCH_HOME=/workspace/cache/torch
python scripts/train.py \
  --config configs/gpu_smoke.yaml \
  --run-name gpu-smoke-v1 2>&1 | tee artifacts/runpod/gpu-smoke-console.log
```

Confirm CUDA mixed precision is enabled, a validation checkpoint is written, the
manifest checksum matches, and `test_split_evaluated` remains false. Full training
may start only if this run and the post-smoke billing check pass.

## Supervised localization run

Build the checksummed box manifest and train the 1024-pixel detector inside the
same guard before the longer classifier run:

```bash
python scripts/build_localization_manifest.py \
  --config configs/localization_1024_runpod.yaml
python scripts/train_bbox_detector.py \
  --config configs/localization_1024_runpod.yaml
```

Training uses only the train/validation box cohorts. Evaluate the locked detector
test split once only after the checkpoint and score policy are frozen; follow
`docs/SUPERVISED_LOCALIZATION.md`. Keep the checkpoint, sidecar, reports, and
logs on the attached network volume.

## Full training and resume commands

Full 1024 training is authorized only as part of the mandatory guarded remote
sequence above. The inner remote command is:

```bash
python scripts/train.py \
  --config configs/highres_runpod.yaml \
  --run-name highres-runpod-v1
```

If the process stops after at least one completed epoch, provision a new guarded
session and resume the same run in place. Do not provide a new run name, and do
not bypass the new session's current-rate check and termination hook:

```bash
python scripts/train.py \
  --config configs/highres_runpod.yaml \
  --resume-from-checkpoint \
  artifacts/highres_runpod/highres-runpod-v1/last_checkpoint.pt
```

Resume validates the model, labels, manifest, training settings, history, and best
checkpoint before restoring model, optimizer, AMP scaler, CUDA RNG, and data-loader
RNG state. It refuses a completed or early-stopped run.

## Snapshot, external backup, and termination gate

After training and validation thresholds are frozen, evaluate the reserved test
exactly once and create the complete inference bundle:

```bash
python scripts/evaluate_and_bundle.py \
  --config configs/highres_runpod.yaml \
  --run-dir artifacts/highres_runpod/highres-runpod-v1 \
  --confirm-test-evaluation
```

The command refuses to run without explicit confirmation or when test outputs
already exist. It uses only frozen validation thresholds and creates the required
`model.pt`, configuration, labels, thresholds, validation metrics, test metrics,
environment, training manifest, and immutable per-image test predictions. The
top-level SHA-256 bundle manifest binds the exact model, preprocessing contract,
and every nested test-prediction file.

Create a verified, content-addressed snapshot on persistent storage:

```bash
python scripts/snapshot_training_run.py \
  --run-dir artifacts/highres_runpod/highres-runpod-v1 \
  --output-dir /workspace/backups \
  --require-final-bundle
```

The command refuses an incomplete final bundle, archives every file, embeds a per-file
SHA-256 inventory, reopens and verifies the archive, and writes an archive SHA-256
sidecar. Copy the resulting archive, manifest, and checksum to a local or external
object-storage location and verify the checksum there.

Do not terminate the Pod or delete its network volume until all of these are true:

- Training is finished or a resumable checkpoint is safely persisted.
- The run snapshot exists under `/workspace/backups`.
- A second copy exists outside the Pod/network volume and its SHA-256 verifies.
- The source manifest, configuration, labels, thresholds, metrics, environment,
  and checkpoint/model files are present.
- The operator has independently confirmed that termination or storage deletion
  is intended.

Deleting a network volume is destructive and is never part of an automated
project script.
