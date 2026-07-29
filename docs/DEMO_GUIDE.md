# Command-line demonstration guide

> **Educational proof of concept. Not for clinical use.**

This guide supports a five-to-ten-minute local demonstration using only
deterministic synthetic patients and ignored local image artifacts.

## Pre-demo check

From the repository root in a VS Code terminal:

```bash
source .venv/bin/activate
export OLLAMA_MODEL='<name-from-ollama-list>'
python scripts/cxr_cli.py llm-status
python scripts/cxr_cli.py readiness \
  --device mps \
  --output artifacts/demo-readiness.json
```

Ollama is the default provider and must be running on the local loopback service.
Continue only when status shows `"configured_provider": "ollama"`,
`"real_provider_connected": true`, `"credential_source": "not_required"`,
`"network_request_performed": false`, and the readiness report shows
`"ready": true`.

## Guided visual workflow

Start the primary demonstration. Add the explicit professional-research
assertion flag when you want the optional free-form local discussion:

```bash
python scripts/cxr_cli.py demo --professional-research-chat
```

The CLI then conducts the workflow in order:

1. Verifies the configured local Ollama model, then displays the nonclinical
   safety notice and local model connection.
2. Lists deterministic synthetic subjects and prompts the human to select one.
3. Deterministically assigns the selected subject one available local
   training-split X-ray from the configured smoke manifest.
4. Renders the actual X-ray pixels directly in the terminal together with the
   synthetic demographics, local path, view position, image dimensions, source
   grouping, manifest version/split, checksum, and synthetic-association notice.
   Dataset reference labels are deliberately withheld. The default copy-safe
   luminance renderer remains visible in terminal transcripts; set
   `demo_images.terminal_truecolor: true` only for a terminal known to preserve
   ANSI foreground/background colors.
5. Opens the same image in the operating system viewer when available.
6. Verifies the complete model bundle, runs the classifier, and persists a new
   synthetic-patient study plus immutable prediction.
7. Displays synthetic patient context and all fourteen probabilities, frozen
   thresholds, and threshold flags as unconfirmed model output.
8. When CAM candidates exist, writes a separate ignored CAM PNG with red boxes
   and keeps the original image unchanged. If an explicit trained-detector
   checkpoint was supplied, it also writes a distinct RetinaNet overlay,
   provenance JSON, and SHA-256 sidecar. The CLI never presents a CAM candidate
   as a supervised detection.
9. Prompts the simulated clinician to accept, edit, or reject the findings and
   manually enter `not_assessed`, `mild`, `moderate`, or `severe`.
10. Retrieves the persisted synthetic context, classifier record, and clinician
   review through exactly three allow-listed local tools, then sends only those
   bounded records to Ollama. The returned structured draft is validated locally
   before persistence.
11. Displays the draft and a high-level record-derived decision trace.
12. If `--professional-research-chat` was supplied, displays the professional
    synthetic-research assertion and opens a separate, ephemeral local Ollama
    discussion. Ask about interpretations, differential considerations, care
    pathways, tests, treatments, medications, monitoring, or escalation; enter
    `done` to continue. The free-form chat cannot write, approve, or feed patient
    messaging.
13. Asks the human to approve or edit the patient-friendly summary and
    educational next steps.
14. Generates and prints the final patient-friendly message only after explicit
    approval, followed by the complete record identifiers and workflow state.

If Ollama returns structurally invalid output, the CLI displays an unvalidated
warning and does not save the text as a workflow draft.

On a headless machine, use:

```bash
python scripts/cxr_cli.py demo --no-open-image
```

The terminal-native X-ray preview and full metadata panel remain visible; only
the additional host viewer is disabled.

Professional-chat history is discarded by default. Add
`--export-research-chat` only when an ignored local JSON research artifact is
intended. See
[PROFESSIONAL_RESEARCH_CHAT.md](PROFESSIONAL_RESEARCH_CHAT.md) for the standalone
chat command and exact boundary.

To include the optional supervised red-box view after training a detector:

```bash
python scripts/cxr_cli.py demo \
  --professional-research-chat \
  --detector-checkpoint \
    artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --detector-device mps \
  --detector-score-threshold 0.25
```

Without `--detector-checkpoint`, the detector is not loaded. A checkpoint
existing is not evidence of useful accuracy; review its frozen validation and
locked-test reports before interpreting its boxes.

To run the completed high-resolution bundle without replacing a working
224-pixel baseline, place it at `artifacts/model_bundle_1024/` and select the
dedicated configuration:

```bash
LLM_PROVIDER=mock python scripts/cxr_cli.py \
  --config configs/local_demo_1024.yaml \
  demo \
  --patient-key SYN-000004 \
  --device mps \
  --detector-checkpoint \
    artifacts/localization/retinanet-r50-fpn-1024-nihbbox-v1/best_detector.pt \
  --detector-device mps \
  --detector-score-threshold 0.25 \
  --no-open-image
```

Replace `LLM_PROVIDER=mock` with an installed loopback-only Ollama model for the
professional local language workflow. The classifier and detector remain
separate: omitting the detector arguments still runs the 1024 classifier.

For the configured multi-label positive demonstration, select subject `4`
(`SYN-000004`). Its configuration-owned override selects
`00017823_000.png`; reference dataset labels remain withheld from the
interactive workflow.

## Reusing command arguments

For a smoother live demonstration, preselect non-subjective inputs while leaving
the human review and approval interactive:

```bash
python scripts/cxr_cli.py demo \
  --patient-key SYN-000001 \
  --device cpu
```

Use `--image <local-png-or-jpeg> --view-position PA|AP` only to intentionally
override the subject-linked catalog image.

## Inspect an existing completed workflow

Individual commands return structured JSON:

```bash
python scripts/cxr_cli.py patients
python scripts/cxr_cli.py studies --patient-key SYN-000001
python scripts/cxr_cli.py show --study-id <study-id>
python scripts/cxr_cli.py history --study-id <study-id>
python scripts/cxr_cli.py state --study-id <study-id>
```

Point out that prediction, review, draft, approval, and patient-message records
have distinct identifiers. None overwrites the previous stage.

## Suggested narration

- “The image is shown separately so the human can inspect what the classifier is
  processing.”
- “The fourteen scores are independent unconfirmed outputs, not diagnoses.”
- “The simulated clinician creates a separate review and types severity
  manually; confidence never becomes severity.”
- “The local Ollama model receives only bounded records retrieved through three
  validated tools after human review.”
- “The draft remains unapproved until the human explicitly accepts or edits it.”
- “The final message is generated only from approved content.”
- “The LLM runs locally, and no real clinical system, real patient data, or
  patient-contact mechanism is connected.”

## Safe failure demonstrations

- Answer `no` at approval and observe that no patient message is created.
- Run `message --study-id <unapproved-study-id>` and observe the nonzero,
  approval-gated failure.
- Enter an `edit` review identical to the model threshold-positive set and
  observe fail-closed validation.
- Run readiness against a missing or altered temporary bundle copy and observe a
  nonzero exit.

Do not tamper with the verified final bundle itself.

## Local Ollama troubleshooting

Confirm Ollama is running and the selected model appears in `ollama list`.
`OLLAMA_BASE_URL` must remain an unauthenticated loopback HTTP endpoint. Models
that cannot satisfy the structured JSON schema fail closed and create no draft.

## Optional OpenRouter troubleshooting

When `LLM_PROVIDER=openrouter`, the provider uses staged requests: one or more required tool-only turns retrieve
the three bounded records, followed by a separate strict structured-output turn.
It does not send `parallel_tool_calls`, because the configured DeepSeek model
does not advertise that parameter.

If generation fails, the CLI reports only safe diagnostics such as HTTP status,
typed error code, and request identifier. It never prints the API key, response
body, or upstream message. Common actionable statuses are 402 for insufficient
credits, 429 for rate limiting, 502 for provider failure, and 503 when no
provider currently satisfies the required parameters. Retry transient
429/502/503 failures; resolve account credit for 402.

## After the demo

- Leave generated files under ignored `artifacts/`.
- Do not commit the SQLite database, normalized images, model bundle, readiness
  report, credentials, or dataset content.
