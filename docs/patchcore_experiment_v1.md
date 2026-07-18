# PatchCore experimental-only workflow

`scripts/run_patchcore_experiment.py` is a separate local experiment path for reviewed KolektorSDD2 samples whose license remains unknown. It does not weaken the formal PatchCore dataset policy and does not update `patchcore_samples`.

## Safety contract

- Dataset: `experimental=true`, `dataset_status=experimental_only`.
- License: `license_verified=false`, `commercial_use_allowed=false`, `production_use_allowed=false`.
- Model: `model_purpose=experimental`, `threshold_status=provisional`, `validated=false`, `active=false`.
- Registry activation rejects experimental, unverified-license, production-blocked, or provisional-threshold PatchCore models server-side.
- Registration derives these restrictions from the artifact manifest; the client cannot opt out of them.
- The formal dataset builder, normal eligibility rules, reviewed sample rows, existing active models, risk rules and unknown-defect rules are unchanged.

## Current deterministic split

The reviewed batch is joined to the original KSDD2 first-batch manifest by SHA-256. The manifest's pre-review suggested uses are used only inside the frozen experiment version:

- `train/good`: 20
- `validation/good`: 5
- `validation/anomaly`: 5
- `test/good`: 5
- `test/anomaly`: 5

The database continues to retain the user's original 30 `training_good` and 10 `validation_anomaly` suggestions. Missing production batch/source-group metadata is recorded as a limitation, so the test result must not be described as production-independent validation.

## Outputs

- Frozen dataset: `storage/datasets/patchcore/<dataset_version>/`
- Model artifact: `storage/models/patchcore/<model_id>/`
- Report: `storage/reports/patchcore/<model_id>/evaluation_report.html`
- Metrics: `evaluation_metrics.json`
- Per-image scores: `scores.csv`

Threshold selection uses validation scores only. Test scores are evaluated once against the selected threshold. Pixel metrics use KSDD2 GT only and do not establish localization accuracy on the target cold-rolled line.
