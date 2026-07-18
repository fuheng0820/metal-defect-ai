# Next Steps

## Before new model training

- Collect production-line validation images and retain reviewer-confirmed hard
  cases under `storage/datasets/hard_cases/`.
- Add authenticated users, role-based permissions, audit retention, and secure
  deployment configuration before exposing the service outside localhost.
- Add asynchronous job execution for long evaluation tasks and a real task
  status API.
- Add PDF rendering with report-template versioning.
- Add human recheck outcomes to inference records and reports.

## Future model capabilities

- Validate an independent fine segmentation model before enabling DeepLabV3+.
- Add PatchCore with a controlled normal-surface reference set.
- Add production calibration for geometry and risk thresholds.
- Add video and real-time camera ingestion after the image workflow is stable.
