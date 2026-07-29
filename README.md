# Chest X-Ray CDS Proof of Concept

> **Educational proof of concept. Not for clinical use.**

Local-first chest X-ray research system for NIH ChestX-ray14, combining
patient-isolated, checksum-verified data pipelines with true-1024 multi-label
training, class-imbalance-aware optimization, supervised RetinaNet/FPN
localization, and content-addressed evaluation artifacts. The runtime supports
Apple MPS and CUDA, while a separate loopback-only Ollama plane provides
source-linked drafting and free-form professional research discussion without
granting the model database or workflow authority.

The project demonstrates reproducible model provenance, strict bundle-integrity
checks, comprehensive discrimination/calibration/subgroup analysis, append-only
synthetic review, and fail-closed human approval in one local system. It is not
a medical device and must not be used for diagnosis, treatment, triage, or real
patient care. Only synthetic patient information belongs in the demo.

## What the demo shows

- Verified local inference across 14 ChestX-ray14 labels
- Configurable 1024×1024 training with DenseNet-121, ConvNeXt-Tiny, Swin V2-T,
  or EfficientNet V2-S backbones
- Asymmetric or capped weighted loss, conservative augmentation, differential
  learning rates, gradient accumulation, early stopping, and macro-AUPRC model
  selection
- Synthetic patient and study records stored in SQLite
- Append-only simulated clinician review with manually entered severity
- Structured LLM drafting from a small, allow-listed set of records
- Application-built, source-linked claim ledgers for persisted evidence
- Optional free-form local professional research chat, ephemeral by default
- A hard approval gate before patient-friendly text can be generated
- Coarse class-activation bounding-box candidates for threshold-positive labels
- Optional 1024×1024 RetinaNet ResNet50-FPN localization trained only on the
  eight NIH findings with supplied boxes
- Preservation of the untouched original plus separate CAM overlays when
  candidates exist and supervised overlays when an explicit checkpoint is used
- Immutable per-image predictions, patient-cluster bootstrap intervals,
  calibration, subgroup analysis, and external-dataset preparation adapters

Model scores are unconfirmed outputs, not diagnoses. Severity is never inferred
from model confidence.

## Requirements

- Python 3.11
- A local model bundle at `artifacts/model_bundle/`, or the completed
  high-resolution bundle at `artifacts/model_bundle_1024/`
- A local ChestX-ray14 demo manifest and images under `data/`

The model bundle, detector checkpoint, radiographs, generated databases,
evaluation outputs, and credentials are not included in this public repository.
See [data/README.md](data/README.md) and
[artifacts/README.md](artifacts/README.md) for the expected local layout.
Supervised localization training additionally requires the complete 1024×1024
NIH PNG collection, `BBox_List_2017.csv`, and the verified classification
split. Detector inference requires a trained checkpoint and its SHA-256 sidecar.

## Quick start

Create the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

If a successful editable install cannot import `cxr_poc` on macOS, clear the
inherited hidden flag once:

```bash
chflags -R nohidden .venv
```

Run the local demo with an installed Ollama model after placing the required
classifier and data artifacts:

```bash
OLLAMA_MODEL='<name-from-ollama-list>' \
  python scripts/cxr_cli.py demo --no-open-image
```

Ollama is the default LLM provider. Its endpoint is restricted to the local
loopback interface, it requires no API key, and structured responses are validated
locally. Use deterministic offline mode for tests:

```bash
LLM_PROVIDER=mock python scripts/cxr_cli.py demo --no-open-image
```

OpenRouter remains optional. Set `LLM_PROVIDER=openrouter`; the CLI then requests
the API key through a hidden prompt and keeps it only in process memory.

On Apple Silicon, `device: auto` selects PyTorch MPS for Metal-accelerated
inference. The high-resolution local profiles use MPS directly, so no MLX model
conversion or duplicate checkpoint format is required.

After placing a finalized 1024-pixel bundle at
`artifacts/model_bundle_1024/`, run the high-resolution local workflow without
replacing the older baseline:

```bash
LLM_PROVIDER=mock python scripts/cxr_cli.py \
  --config configs/local_demo_1024.yaml \
  demo \
  --patient-key SYN-000004 \
  --device mps \
  --no-open-image
```

To add the separately trained supervised red-box view, append:

```bash
--detector-checkpoint \
  artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
--detector-device mps \
--detector-score-threshold 0.25
```

## Research tracks

The repository includes two independently evaluable model tracks:

```bash
# Four-backbone, 14-label classifier at a retained 1024×1024 input
python scripts/train.py \
  --config configs/highres_local.yaml \
  --run-name highres-local-v1

# Eight-label RetinaNet detector using only supplied NIH box annotations
python scripts/build_localization_manifest.py \
  --config configs/localization_1024.yaml
python scripts/train_bbox_detector.py \
  --config configs/localization_1024.yaml
```

Training code, evaluation code, and a runnable configuration do not imply that a
new model is accurate. Report results only from a completed, checksummed
validation/test artifact. A completed frozen internal run now documents the
1024-pixel DenseNet classifier and supervised RetinaNet detector alongside the
older 224-pixel baseline in [docs/EVALUATION.md](docs/EVALUATION.md). The
high-resolution classifier reached test macro AUPRC 0.249, macro AUROC 0.838,
and macro F1 0.309; the detector reached test macro AP50 0.106 and
mAP50–95 0.043 on the small selected NIH box subset. These are research
measurements, not clinical or external validation.

## Verify the project

```bash
ruff check .
ruff format --check .
pytest
```

For a complete guided walkthrough, see
[docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md). Important safety and interpretation
limits are documented in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
The local-system architecture and remaining validation gates are documented in
[docs/LOCAL_SYSTEM.md](docs/LOCAL_SYSTEM.md).
The metric and artifact contract is documented in
[docs/RESEARCH_EVALUATION.md](docs/RESEARCH_EVALUATION.md), and the trained-box
track in
[docs/SUPERVISED_LOCALIZATION.md](docs/SUPERVISED_LOCALIZATION.md).
The evidence/chat separation and professional operator workflow are documented
in [docs/PROFESSIONAL_RESEARCH_CHAT.md](docs/PROFESSIONAL_RESEARCH_CHAT.md).

## Repository layout

```text
configs/       Local demo and training configuration
data/          Ignored local dataset storage
artifacts/     Ignored model and generated output storage
src/cxr_poc/   Application package
scripts/       Demo, data, training, and verification commands
tests/         Automated tests
docs/          Architecture, evaluation, limitations, and demo guidance
```

## Public-repository safety

The ignore rules exclude local environments, credentials, datasets, model files,
databases, generated artifacts, and logs. Before publishing changes, inspect
`git status` and never force-add ignored files. If a real credential is ever
committed, revoke it immediately; deleting it in a later commit does not remove
it from Git history.
