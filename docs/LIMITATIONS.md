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
- The evaluated baseline was trained on one historical dataset. No independent
  external-site, prospective, temporal, or geographic validation was performed.
  CheXpert and VinDr preparation adapters are implemented, but an adapter is not
  a completed external evaluation.
- Only the configured frontal PA/AP demonstration path is supported. DICOM,
  lateral views, image-quality assessment, device annotations, and laterality
  handling are absent.
- The evaluation suite can report calibration, patient-cluster confidence
  intervals, and exploratory age/recorded-sex/AP–PA subgroups. A frozen internal
  report now establishes those results for the selected 1024-pixel classifier,
  but the available demographic fields and single-dataset design do not support
  broad fairness conclusions.
- NIH contains invalid recorded ages; the evaluation code quarantines ages
  outside 0–120 from age-subgroup analysis without removing those images from
  overall model metrics.

## Model behavior

- The fourteen sigmoid outputs are independent statistical scores, not confirmed
  findings or diagnoses.
- The optional CAM path returns coarse, unvalidated activation-derived
  bounding-box candidates. These are not verified lesion detections or faithful
  explanations of why a score was produced.
- A separate supervised RetinaNet now has a frozen internal result, but its
  locked-test macro AP50 is only 0.106 and mAP50–95 is 0.043. It establishes a
  functional research baseline, not useful clinical localization.
- The NIH localization subset is small and selected: 984 boxes across 880 images
  for eight findings. Missing annotations are not negative labels. There are no
  localization confidence intervals, external localization results, or
  population-like normal-image false-positive estimates.
- Per-label thresholds maximize F1 on one validation split and may overfit that
  split. The high-resolution track still freezes validation-derived thresholds;
  none are clinical cutoffs.
- Rare labels have limited support. For example, the test set contains only 15
  positive Hernia labels. Its 1024-pixel AUPRC is 0.127 and F1 is 0.121, so
  point estimates remain unstable despite improvement over the older run.
- Performance varies substantially across labels. The 1024-pixel classifier's
  macro test AUPRC is 0.249 and macro F1 is 0.309; Pneumonia AUPRC is only
  0.046.
- The current demo may still use the older verified 224×224 bundle unless the
  user explicitly installs the new local bundle. The classifier and detector
  tracks retain a 1024×1024 input before native hierarchical downsampling, but
  completed internal held-out evaluation does not make either a clinically
  validated replacement.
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
- The optional OpenRouter adapter and any configured language model are not
  clinically validated. Structured schemas and source checks cannot establish
  factual or medical correctness.
- When explicitly enabled, OpenRouter draft generation sends synthetic patient
  context, unconfirmed classifier records, and simulated-clinician review
  content to its routed provider. Do not use real patient data.
- The API key is collected with `getpass` for each CLI process and is not
  persisted, but this is not a production secrets-management system.
- Web retrieval is disabled. The system does not consult current guidelines or
  patient-specific medical evidence.
- Structured validation enforces record shape and source-grounding checks
  constrain provenance, but neither establishes clinical correctness.
- The opt-in professional research chat intentionally permits free-form
  discussion of interpretations and options. Prompted evidence categories are
  not a factuality guarantee.
- Professional chat is isolated from persistence and held in memory by default.
  It has no database, approval, patient-message, shell, web, or contact tool.
  An explicitly requested ignored transcript export is still not a clinical
  record.
- The CLI decision trace is an inspectable summary derived from tool use and
  structured fields. It is not the provider's private chain-of-thought.
- The draft and patient explanation are educational text only. A simulated
  approval does not make them suitable for real patient communication.

## Application and operations

- SQLite and a guided CLI are used for a local single-user demonstration.
- The classifier and detector use PyTorch MPS on supported Apple hardware and
  CUDA in the prepared RunPod profiles. Runtime acceleration does not change
  validation limits.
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
- researching supervised bounding-box localization against supplied
  annotations;
- exploring provenance-preserving human review;
- testing an approval-gated LLM workflow with synthetic records; and
- presenting software-safety concepts in a nonclinical setting.

Any expansion toward real data or real clinical use requires a new scope,
qualified clinical and regulatory leadership, formal risk management, data
governance, security engineering, external validation, and prospective human
evaluation.
