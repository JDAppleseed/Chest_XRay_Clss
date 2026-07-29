# Generated artifacts directory

Generated content under this directory is intentionally excluded from Git. This
includes checkpoints, complete model bundles, TensorBoard logs, JSON/CSV metrics,
SQLite databases, synthetic patient records, uploaded demo images, and readiness
reports.

Smoke runs write a named directory under `artifacts/smoke/` containing
`best_model.pt`, `last_checkpoint.pt`, configuration, labels, thresholds,
validation metrics, training history, TensorBoard events, environment details, and
manifest provenance. These are pipeline-verification artifacts, not complete final
model bundles and not evidence of clinical performance.

The verified baseline bundle may be staged at `artifacts/model_bundle/`.
High-resolution classifier runs use `artifacts/highres_local/` or
`artifacts/highres_runpod/`. Supervised RetinaNet checkpoints and reports use
`artifacts/localization/`. Immutable prediction/evaluation artifacts use
`artifacts/predictions/`, `artifacts/evaluations/`, or `artifacts/external/`.

The local demo writes its SQLite database, copied demo inputs, CAM overlays,
optional detector overlays/provenance, and optional research-chat exports under
`artifacts/local_demo/`. These may contain synthetic-patient records, model
outputs, and operator-entered research text, but never real patient information.

`artifacts/demo-readiness.json` is evidence only that the current local bundle
and synthetic workflow passed the software audit. It is generated state, not a
tracked source artifact or evidence of clinical performance.
