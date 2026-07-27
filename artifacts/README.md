# Generated artifacts directory

Generated content under this directory is intentionally excluded from Git. This
includes checkpoints, complete model bundles, TensorBoard logs, JSON/CSV metrics,
SQLite databases, synthetic patient records, uploaded demo images, and readiness
reports.

Milestone 3 smoke runs write a named directory under `artifacts/smoke/` containing
`best_model.pt`, `last_checkpoint.pt`, configuration, labels, thresholds,
validation metrics, training history, TensorBoard events, environment details, and
manifest provenance. These are pipeline-verification artifacts, not complete final
model bundles and not evidence of clinical performance.

Milestone 5's verified final bundle may be staged at `artifacts/model_bundle/`.
Milestone 6 writes its SQLite demonstration database under
`artifacts/local_demo/`. Both locations remain ignored by Git. The database may
contain generated synthetic-patient records and model outputs, but never real
patient information.

Milestone 9 may write `artifacts/demo-readiness.json`. A ready report is evidence
that the current local bundle and database passed the final audit; it is generated
state, not a tracked source artifact.
