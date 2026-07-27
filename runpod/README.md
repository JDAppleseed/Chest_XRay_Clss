# Reproducible RunPod workflow

> **Educational proof of concept. Not for clinical use.**

This runbook defines a reproducible single-GPU RunPod training workflow. Cloud
resources are never created by the repository. Review current pricing,
availability, storage requirements, and termination settings before starting any
paid resource.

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
- Container environment:
  `CXR_CONTAINER_IMAGE=<the exact digest-pinned reference above>`.
- Optional persistent cache environment:
  `TORCH_HOME=/workspace/cache/torch` and `PIP_CACHE_DIR=/workspace/cache/pip`.
- SSH access as needed for VS Code; JupyterLab is not required for training.
- Keep the container start command supplied by the official image.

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

After the tracked project source exists at the path above, connect through SSH or
the VS Code remote terminal and run:

```bash
cd /workspace/chest-xray-cds-poc
export CXR_CONTAINER_IMAGE='runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04@sha256:61a4aafb0094cd773f11eefa378929d5a687bd775febeb78eac62fc824141fb5'
bash runpod/bootstrap.sh
```

The bootstrap uses a persistent virtual environment with the base image's CUDA
PyTorch packages, installs the exact non-PyTorch lock, verifies every locked
distribution and version independently of unrelated base-image packages, and
saves `artifacts/runpod/environment-preflight.json`. It fails if `tmux`, Git,
CUDA, or the expected runtime is unavailable.

## Download and validate the full dataset

Run the download in a durable terminal. Detach with `Ctrl-b`, then `d`; reattach
with `tmux attach -t cxr-data`.

```bash
tmux new -s cxr-data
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

After the complete preflight passes, run only the bounded two-batch CUDA smoke:

```bash
tmux new -s cxr-gpu-smoke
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

## Full training and resume commands

These commands are authorized for Milestone 5 only within the resource and budget
guards above:

```bash
tmux new -s cxr-full-train
cd /workspace/chest-xray-cds-poc
source .venv-runpod/bin/activate
export TORCH_HOME=/workspace/cache/torch
python scripts/train.py \
  --config configs/full_train.yaml \
  --run-name full-train-v1 2>&1 | tee artifacts/runpod/full-train-v1-console.log
```

If the process stops after at least one completed epoch, resume the same run in
place. Do not provide a new run name:

```bash
python scripts/train.py \
  --config configs/full_train.yaml \
  --resume-from-checkpoint \
  artifacts/full_train/full-train-v1/last_checkpoint.pt \
  2>&1 | tee -a artifacts/runpod/full-train-v1-console.log
```

Resume validates the model, labels, manifest, training settings, history, and best
checkpoint before restoring model, optimizer, AMP scaler, CUDA RNG, and data-loader
RNG state. It refuses a completed or early-stopped run.

## Snapshot, external backup, and termination gate

After training and validation thresholds are frozen, evaluate the reserved test
exactly once and create the complete inference bundle:

```bash
python scripts/evaluate_and_bundle.py \
  --config configs/full_train.yaml \
  --run-dir artifacts/full_train/full-train-v1 \
  --confirm-test-evaluation
```

The command refuses to run without explicit confirmation or when test outputs
already exist. It uses only frozen validation thresholds and creates the required
`model.pt`, configuration, labels, thresholds, validation metrics, test metrics,
environment, and training-manifest files plus a SHA-256 bundle manifest.

Create a verified, content-addressed snapshot on persistent storage:

```bash
python scripts/snapshot_training_run.py \
  --run-dir artifacts/full_train/full-train-v1 \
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
