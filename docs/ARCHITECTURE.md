# Architecture and safety boundaries

> **Educational proof of concept. Not for clinical use.**

This project is a local, single-user demonstration. It separates image-model
inference, immutable provenance, simulated-clinician decisions, LLM drafting, and
patient-friendly output so each transition can fail closed.

## System overview

```mermaid
flowchart LR
    NIH[NIH ChestX-ray14] --> Manifest[Checksummed patient-level manifest]
    Manifest --> Train[1024 multi-label training and validation]
    Train --> Bundle[Complete checksummed model bundle]
    Train --> Predictions[Immutable per-image predictions]
    Predictions --> Evaluation[Calibration, bootstrap, subgroup, and external evaluation]

    NIH --> Boxes[Supplied 8-label boxes]
    Boxes --> Detector[1024 RetinaNet ResNet50-FPN]
    Detector --> DetectionArtifacts[Checksummed detections and red-box overlay]

    Upload[Saved or uploaded X-ray] --> Inference[Local bundle verification and inference]
    Bundle --> Inference
    Inference --> DB[(SQLite append-only records)]

    CLI[Guided command-line demo] --> Demo[Demo service]
    CLI --> Viewer[Operating-system image viewer]
    Demo --> Inference
    Demo --> Workflow[Workflow service]
    Workflow --> DB

    Agent[Bounded draft agent] --> Tools[Three allow-listed read tools]
    Tools --> Workflow
    Agent --> Ollama[Loopback-only Ollama]
    Workflow --> Agent
    Agent --> Chat[Isolated ephemeral professional chat]

    DB --> CLI
```

The classifier, supervised detector, evaluation suite, and language-model planes
are independent. Detector outputs and research-chat prose are never workflow
facts. Model probabilities are stored unchanged, and simulated-clinician
corrections create new review records rather than changing a prediction.

## Persisted workflow

```text
PREDICTED
→ CLINICIAN_REVIEWED
→ CLINICIAN_SUMMARY_APPROVED
→ PATIENT_MESSAGE_CREATED
```

The database preserves:

1. Synthetic patient and imaging-study provenance.
2. The complete 14-label prediction, frozen thresholds, bundle hash, training
   manifest hash, and input-image hash.
3. One or more append-only simulated-clinician reviews with explicit manual
   severity provenance.
4. Structured LLM drafts with provider, model, prompt version, source record IDs,
   and sanitized tool logs.
5. Explicit clinician approval or edit.
6. Patient-friendly output linked to that approval.

Patient-message generation first loads an approved summary. The workflow service
rejects an absent approval, an approval belonging to another study, duplicate
message creation, or content that differs from the approved summary and next
steps.

## Trust boundaries

### Image model

- Reads one normalized image and the complete verified bundle.
- Produces independent sigmoid probabilities for the configured label order.
- Does not assign severity or create clinical decisions.
- Does not use the LLM.

The 1024-pixel training track can build DenseNet-121, ConvNeXt-Tiny, Swin V2-T,
or EfficientNet V2-S. Architecture, input size, label order, source-manifest
checksum, thresholds, and weights are bound into the resulting artifacts. The
currently shipped local bundle remains the earlier 224-pixel DenseNet baseline
until a high-resolution run is completed and evaluated.

### Supervised detector

- Is loaded only when the operator supplies an explicit checksummed checkpoint.
- Uses RetinaNet ResNet50-FPN at 1024×1024 for the eight NIH findings with
  supplied box supervision.
- Produces separate ignored JSON/provenance and red-overlay artifacts.
- Cannot change classifier scores, reviews, approvals, or patient messages.
- Is evaluated against a locked box cohort independently of the classifier.

### Simulated clinician

- Chooses accept, edit, or reject.
- Selects the reviewed finding set.
- Enters severity manually as `not_assessed`, `mild`, `moderate`, or `severe`.
- Reviews or edits the patient-friendly approval copy.

### LLM agent

- Receives no SQLAlchemy session, raw SQL, shell, Python, filesystem, or web tool.
- May call only `get_case_context`, `get_model_predictions`, and
  `get_clinician_review`.
- Starts with isolated context for each study.
- Uses loopback-only Ollama by default; OpenRouter is optional and the
  deterministic mock is explicit offline/test mode.
- Requires no credential for Ollama. Optional OpenRouter authentication is
  collected through `getpass` and retained only in the current process.
- Uses Pydantic-generated strict tool/output schemas and a five-turn maximum.
- Cannot save, approve, contact a patient, place an order, or write to the
  database directly.

Every new persisted draft also carries an application-built grounded-claim
ledger. Each case-specific claim identifies its evidence class, source record
IDs, and source fields. The agent and workflow service independently rebuild the
ledger from the validated records and require an exact match before persistence.
Model-authored prose is advisory and cannot become a sourced claim.

### Professional research chat

- Is a distinct, explicit opt-in capability for local Ollama.
- Requires the `PROFESSIONAL-SYNTHETIC-RESEARCH` operator assertion.
- Receives only a detached copy of the validated draft and grounded claims.
- Uses free-form text without a JSON schema, tools, workflow service, or database.
- May discuss professional topics naturally, while its prompt requires clear
  separation of record evidence, model output, clinician review, general
  information, and unknowns.
- Keeps history in memory and discards it by default.
- Can only create an optional ignored research-transcript export; it cannot
  write a workflow record, approve content, or create a patient message.

See [PROFESSIONAL_RESEARCH_CHAT.md](PROFESSIONAL_RESEARCH_CHAT.md) for the full
boundary and operator workflow.

### Command-line demonstration

- Uses detached Pydantic workflow snapshots rather than direct SQL.
- Prompts the human to select a synthetic subject, then deterministically maps
  that subject to an available local training-split X-ray from the configured
  smoke manifest.
- Renders the actual X-ray pixels in the terminal with bounded technical,
  manifest, source, and synthetic-association metadata. Reference dataset labels
  are withheld from the interaction.
- Opens the selected X-ray in the host operating system's image viewer when
  available; `--no-open-image` disables only this secondary viewer.
- Loads the verified model only for a new classifier run.
- Displays all fourteen unconfirmed scores, synthetic context, draft content, and
  final approved message in sequence.
- Requires a manual clinician decision, manual severity, and explicit approval;
  the workflow service independently enforces the patient-message gate.

## Artifact boundaries

Tracked source contains configuration, code, tests, documentation, and empty
storage guides. The following remain ignored:

- NIH images and archives
- Model checkpoints and final bundle
- SQLite databases and synthetic records
- Uploaded demonstration images
- Run logs, TensorBoard events, and generated readiness reports
- API keys, Kaggle credentials, and `.env`

OpenRouter receives synthetic patient context, safe persisted image metadata,
unconfirmed classifier records, and simulated-clinician review content during
draft generation. It does not receive image pixels, source reference labels, or
real patient data. The API key is never accepted in command arguments, loaded
from environment variables, persisted, or included in provider/tool logs.

The final model is usable only as a complete bundle. `model.pt` alone is not an
accepted inference artifact.
