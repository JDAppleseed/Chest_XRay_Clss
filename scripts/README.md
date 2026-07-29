# Scripts

Available entry points:

- `python scripts/cxr_cli.py demo` runs the primary guided visual workflow:
  synthetic-subject selection, deterministic local training-image assignment,
  terminal-native X-ray and provenance visualization, verified inference,
  all-label output, human review with manual severity, bounded real-LLM drafting,
  explicit approval/editing, final patient-friendly message, and persisted
  history.
- `python scripts/cxr_cli.py <command> ...` provides structured JSON commands for
  individual workflow operations and automation. Commands are `llm-status`,
  `patients`, `studies`, `predict`, `show`, `review`, `draft`, `approve`,
  `message`, `professional-chat`, `history`, `state`, and `readiness`.
- `python scripts/cxr_cli.py professional-chat --study-id ... --operator-assertion
  PROFESSIONAL-SYNTHETIC-RESEARCH` runs a separate, free-form local professional
  discussion using a detached grounded-claim ledger. History is in memory only
  unless `--export-transcript` explicitly writes an ignored research artifact;
  the capability has no workflow-write, approval, or patient-message path.
- `python scripts/prepare_real_smoke_data.py --sample-size 32` selectively prepares
  a uniquely metadata-matched, real NIH-derived local fixture.
- `python scripts/prepare_archive_subset.py --config configs/smoke.yaml
  --dataset-root data/raw/nih_chestxray14_full` prepares a deterministic,
  patient-complete smoke subset from a full local Kaggle download without assigning
  split membership.
- `python scripts/build_manifest.py --config configs/smoke.yaml` validates source
  metadata/images and writes the versioned patient-level split manifest.
- `python scripts/train.py --config configs/highres_local.yaml --run-name ...`
  trains a configured 14-logit classifier at 1024×1024 without loading test
  rows. DenseNet-121, ConvNeXt-Tiny, Swin V2-T, and EfficientNet V2-S are
  supported.
- `python scripts/build_localization_manifest.py --config
  configs/localization_1024.yaml` imports and verifies the supplied NIH box
  annotations against the existing patient split.
- `python scripts/train_bbox_detector.py --config
  configs/localization_1024.yaml` trains the 1024×1024 RetinaNet/FPN detector on
  the eight box-supervised findings.
- `python scripts/evaluate_bbox_detector.py ...` reports class-matched AP,
  IoU/IoBB, and FROC; locked-test use requires an explicit acknowledgment.
- `python scripts/run_bbox_detector.py ... --overlay ...` writes a checksummed
  detection artifact and a separate red-box image without modifying the source.
- `python scripts/create_prediction_artifact.py ... --model-artifact-sha256 ...`
  freezes a per-image classification table together with the exact serialized
  checkpoint/model identity that produced it.
- `python scripts/run_research_evaluation.py ...` creates content-addressed
  discrimination, calibration, patient-bootstrap, subgroup, and data-quality
  reports from an immutable per-image prediction artifact. Exact threshold keys
  are required by default; use `--threshold-projection nih-chestxray14` only to
  project a known full NIH threshold map onto an external artifact's documented
  label subset.
- `python scripts/prepare_chexpert_external.py ...` and
  `prepare_vindr_external.py ...` prepare no-download, locally authorized
  external evaluation manifests.
- `python scripts/runpod_preflight.py --phase environment|training` verifies the
  pinned RunPod/CUDA environment and, for training, the complete data/manifest
  contract.
- `python scripts/runpod_budget_guard.py ... --plan-only` validates the USD $50
  high-resolution RunPod budget contract and writes a conservative cost plan.
  Paid training additionally requires a freshly verified hourly GPU rate and an
  explicit accrued-spend amount, applies a 24-hour session ceiling, and requires
  an external automatic Pod-termination hook. Run it locally around one
  foreground SSH subprocess spanning paid setup, smoke, training, and snapshot;
  it cannot itself verify that provider billing stopped.
- `python scripts/download_runpod_dataset.py` downloads the complete Kaggle
  package directly to persistent `/workspace` storage.
- `python scripts/snapshot_training_run.py --run-dir ...` creates and verifies a
  content-addressed backup archive before Pod termination.
- `python scripts/evaluate_and_bundle.py --config ... --run-dir ...
  --confirm-test-evaluation` evaluates the reserved test once with frozen
  validation thresholds and writes the complete inference bundle.
- `python scripts/run_local_demo.py --config configs/local_demo.yaml --image ...
  --view-position PA|AP` verifies the complete model bundle, runs one-image local
  inference with coarse CAM localization candidates, seeds deterministic
  synthetic patients, and persists the study plus immutable 14-label prediction
  in SQLite.
- `python scripts/benchmark_local_inference.py --image ... --device mps` reports
  privacy-safe end-to-end latency, throughput, backend, and runtime metadata.
- `python scripts/record_clinician_review.py --config configs/local_demo.yaml
  --prediction-id ... --decision accept|edit|reject --severity ...` appends a
  simulated-clinician review. Findings are repeated with `--finding`; severity is
  always an explicit manual entry.
- `python scripts/verify_demo_readiness.py --config configs/local_demo.yaml
  --device cpu --output artifacts/demo-readiness.json` performs the final
  read-only bundle, strict-load, evaluation, database, workflow, and CLI
  readiness audit. It exits nonzero unless every check passes.

Launch the guided demo from the repository root:

```bash
python scripts/cxr_cli.py demo
```

The CLI defaults to local Ollama on the loopback interface. Select an installed
model with `OLLAMA_MODEL`; no API key or external request is required.
`LLM_PROVIDER=mock` is deterministic offline/test mode, and
`LLM_PROVIDER=openrouter` enables the optional hidden-key remote adapter.
