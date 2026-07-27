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
  `message`, `history`, `state`, and `readiness`.
- `python scripts/prepare_real_smoke_data.py --sample-size 32` selectively prepares
  a uniquely metadata-matched, real NIH-derived local fixture.
- `python scripts/prepare_archive_subset.py --config configs/smoke.yaml
  --dataset-root data/raw/nih_chestxray14_full` prepares a deterministic,
  patient-complete smoke subset from a full local Kaggle download without assigning
  split membership.
- `python scripts/build_manifest.py --config configs/smoke.yaml` validates source
  metadata/images and writes the versioned patient-level split manifest.
- `python scripts/train.py --config configs/smoke.yaml` trains and validates the
  ImageNet-pretrained 14-logit DenseNet-121 without loading test rows.
- `python scripts/runpod_preflight.py --phase environment|training` verifies the
  pinned RunPod/CUDA environment and, for training, the complete data/manifest
  contract.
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
