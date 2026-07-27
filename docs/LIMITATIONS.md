# Limitations and prohibited interpretations

> **Educational proof of concept. Not for clinical use.**

This project must not be used to diagnose, triage, treat, monitor, or communicate
with real patients. It has not been reviewed as a medical device and has no
clinical, regulatory, security, or operational validation.

## Dataset and labels

- ChestX-ray14 labels were derived from report text and contain known label noise;
  they are not a prospectively adjudicated ground truth.
- `No Finding` is represented only as the absence of the fourteen extracted
  labels. It does not prove that an image or patient is healthy.
- The model was trained on one historical dataset. No independent external-site,
  prospective, temporal, or geographic validation was performed.
- Only the configured frontal PA/AP demonstration path is supported. DICOM,
  lateral views, image-quality assessment, device annotations, and laterality
  handling are absent.
- Subgroup performance, fairness, calibration, uncertainty calibration, and
  confidence intervals were not evaluated.

## Model behavior

- The fourteen sigmoid outputs are independent statistical scores, not confirmed
  findings or diagnoses.
- The optional CAM path returns coarse, unvalidated activation-derived
  bounding-box candidates. These are not verified lesion detections or faithful
  explanations of why a score was produced.
- Per-label thresholds maximize F1 on one validation split and may overfit that
  split. They are not clinical cutoffs.
- Rare labels have limited support. For example, the test set contains only 15
  positive Hernia labels, with AUPRC 0.030 and F1 0.038.
- Performance varies substantially across labels. Macro test AUPRC is 0.225 and
  macro F1 is 0.288.
- ImageNet pretraining and resizing to 224×224 may discard clinically relevant
  detail.
- Uploaded files are decoded as images but are not verified to be chest
  radiographs or to meet acquisition-quality requirements.

## Severity

ChestX-ray14 does not provide a suitable severity target. There is no automated
severity model. Confidence, threshold status, or label count is never converted
into severity.

The four severity values in this project are manual simulated-clinician inputs:

- `not_assessed`
- `mild`
- `moderate`
- `severe`

They are workflow demonstration fields, not clinically validated assessments.

## Synthetic context and LLM

- All patient context is generated and synthetic. It is intentionally sparse and
  cannot represent a real clinical history.
- The deterministic mock LLM is a predictable test component, not a clinical
  language model.
- Local Ollama execution keeps requests on the configured loopback service but
  does not establish medical correctness, privacy compliance, or model fitness.
- The real OpenRouter adapter and configured network model are not clinically
  validated. Structured schemas and source checks cannot establish the factual
  or medical correctness of generated text.
- Real draft generation sends explicitly synthetic patient context, unconfirmed
  classifier records, and simulated-clinician review content to OpenRouter and
  its routed model provider. Do not use real patient data.
- The API key is collected with `getpass` for each CLI process and is not
  persisted, but this is not a production secrets-management system.
- Web retrieval is disabled. The system does not consult current guidelines or
  patient-specific medical evidence.
- Structured validation enforces record shape and source-grounding checks
  constrain provenance, but neither establishes clinical correctness.
- Simulation mode intentionally applies no diagnosis, care-pathway, treatment,
  medication, ordering, or raw-score phrase filter. The LLM can discuss these
  topics candidly with the simulated medical professional.
- The remaining response constraints are structural record validity, source
  provenance, synthetic-only context, and the visible not-for-clinical-use
  disclaimer.
- The clinician chat is held in process for the current demo and is not persisted
  as a clinical record.
- The CLI decision trace is an inspectable summary derived from tool use and
  structured fields. It is not the provider's private chain-of-thought.
- The draft and patient explanation are educational text only. A simulated
  approval does not make them suitable for real patient communication.

## Application and operations

- SQLite and a guided CLI are used for a local single-user demonstration.
- The current classifier uses PyTorch MPS on supported Apple hardware. Runtime
  acceleration does not change the model's validation limits.
- There is no production authentication, authorization, audit-log service,
  encryption/key management, backup policy, concurrency design, availability
  target, or disaster recovery.
- There is no DICOM integration, PACS/RIS/EHR connection, order entry, clinician
  inbox, notification, or patient-contact capability.
- Append-only ORM protections are application controls, not tamper-proof storage.
- The CLI and operating-system image-viewer launch are not production-hardened.
  On a headless host, the demo prints the image path and can use
  `--no-open-image`.
- The project does not manage consent, privacy, retention, data-use agreements,
  HIPAA, or other compliance obligations.

## Appropriate use

Appropriate use is limited to:

- learning how patient-level data separation works;
- demonstrating reproducible multi-label training and evaluation;
- exploring provenance-preserving human review;
- testing an approval-gated LLM workflow with synthetic records; and
- presenting software-safety concepts in a nonclinical setting.

Any expansion toward real data or real clinical use requires a new scope,
qualified clinical and regulatory leadership, formal risk management, data
governance, security engineering, external validation, and prospective human
evaluation.
