"""Pure rule tests for ConfidenceAssessmentV1; no model or database writes."""

from __future__ import annotations

import copy
import json
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.inspection_result import (  # noqa: E402
    DefectInstance,
    ImageQuality,
    InspectionResultV1,
    ModelRun,
    ModelRuns,
    RiskResult,
)
from backend.app.services.confidence_service import (  # noqa: E402
    assess_inspection_confidence,
    load_confidence_config,
    validate_confidence_config,
)
from backend.app.services.result_normalizer import normalize_legacy_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def result(
    confidences=(0.8,),
    *,
    detection_status="succeeded",
    detection_executed=True,
    quality_status="pass",
    quality_gate="allow",
    segmentation_status="succeeded",
    segmentation_executed=True,
    segmentation_provisional=False,
    risk_level="low",
    risk_review=False,
) -> InspectionResultV1:
    defects = [DefectInstance(defect_id=f"D{index}", class_name="crease", confidence=value) for index, value in enumerate(confidences, 1)]
    warnings = ["Segmentation geometry is provisional cross-dataset evidence."] if segmentation_provisional else []
    return InspectionResultV1(
        record_id="REC_CONF_TEST",
        status="succeeded" if detection_status == "succeeded" else "partial",
        quality=ImageQuality(evaluated=True, assessment_version="1.0", status=quality_status, gate_decision=quality_gate, score=90, provisional=True),
        model_runs=ModelRuns(
            detection=ModelRun(enabled=True, executed=detection_executed, model_name="Detector", model_version="1", status=detection_status),
            segmentation=ModelRun(enabled=True, executed=segmentation_executed, model_name="Segmenter", model_version="1", status=segmentation_status),
            anomaly=ModelRun(enabled=False, executed=False, status="unavailable"),
        ),
        defects=defects,
        risk=RiskResult(level=risk_level, score=0.5, provisional=True, review_required=risk_review),
        warnings=warnings,
    )


def codes(assessment) -> set[str]:
    return {item.code for item in assessment.reasons}


def main() -> int:
    cfg = load_confidence_config()
    good = assess_inspection_confidence(result(), cfg)
    check(good.status == "reliable" and good.decision == "allow", "high-confidence complete result is allowed under current rules")
    check(good.components.detection_confidence.mean_confidence == 0.8, "detection confidence summary is calculated")
    check(good.provisional and any("不是统计学" in item for item in good.warnings), "score is explicitly provisional and uncalibrated")

    warning = assess_inspection_confidence(result(quality_status="warning", quality_gate="allow_with_warning"), cfg)
    check(warning.status == "caution" and "QUALITY_WARNING" in codes(warning), "quality warning produces caution")

    rejected = assess_inspection_confidence(result(quality_status="reject", quality_gate="reject"), cfg)
    check(rejected.status == "blocked" and rejected.decision == "block" and rejected.score is None, "quality reject is a hard block with no averaged score")

    failed = assess_inspection_confidence(result(detection_status="failed", detection_executed=True), cfg)
    check(failed.status == "blocked" and "DETECTION_FAILED" in codes(failed), "detection failure cannot be reliable")
    check(failed.score is None, "failed core detection has null system score")

    not_run = assess_inspection_confidence(result((), detection_status="not_executed", detection_executed=False), cfg)
    empty = assess_inspection_confidence(result(()), cfg)
    check("DETECTION_NOT_EXECUTED" in codes(not_run) and not_run.status == "blocked", "detection not executed is blocked explicitly")
    check("NO_DETECTIONS" in codes(empty) and "DETECTION_NOT_EXECUTED" not in codes(empty), "successful no-detection result is distinct from not executed")
    check("LOW_DETECTION_CONFIDENCE" not in codes(empty), "no detections are not treated as low confidence")

    low = assess_inspection_confidence(result((0.4, 0.8)), cfg)
    severe = assess_inspection_confidence(result((0.2, 0.8)), cfg)
    check("LOW_DETECTION_CONFIDENCE" in codes(low) and low.status == "caution", "low-confidence box triggers caution reason")
    check("SEVERE_LOW_CONFIDENCE" in codes(severe) and severe.decision == "review", "severe low confidence triggers review")

    missing = assess_inspection_confidence(result((0.8, None, None)), cfg)
    check("CONFIDENCE_MISSING_EXCESSIVE" in codes(missing) and missing.decision == "review", "excessive missing confidence is detected")
    check(missing.components.detection_confidence.missing_confidence_count == 2, "missing confidence count is summarized without converting to zero")

    risk_review = assess_inspection_confidence(result(risk_review=True), cfg)
    high_review = assess_inspection_confidence(result(risk_level="high", risk_review=True), cfg)
    check("RISK_REVIEW_REQUIRED" in codes(risk_review) and risk_review.decision == "review", "risk review signal triggers review without changing risk")
    check(high_review.review_priority == "high" and "HIGH_RISK_RESULT" in codes(high_review), "high risk raises priority when review is already required")

    seg_missing = assess_inspection_confidence(result(segmentation_status="not_executed", segmentation_executed=False), cfg)
    seg_failed = assess_inspection_confidence(result(segmentation_status="failed", segmentation_executed=True), cfg)
    seg_provisional = assess_inspection_confidence(result(segmentation_provisional=True), cfg)
    check("SEGMENTATION_NOT_EXECUTED" in codes(seg_missing) and seg_missing.decision == "allow_with_warning", "missing segmentation is a warning, not no-defect proof")
    check("SEGMENTATION_FAILED" in codes(seg_failed) and seg_failed.decision == "review", "segmentation failure requests review")
    check("SEGMENTATION_PROVISIONAL" in codes(seg_provisional), "cross-dataset segmentation is provisional evidence")

    check("ANOMALY_EVIDENCE_UNAVAILABLE" in codes(good), "unexecuted PatchCore is represented as unavailable evidence")
    check(good.components.anomaly_evidence.score is None and good.decision == "allow", "missing PatchCore creates no anomaly score and does not force review")

    original = result((0.8, 0.9))
    before = original.model_dump(mode="json")
    first = assess_inspection_confidence(original, cfg)
    second = assess_inspection_confidence(original, cfg)
    check(original.model_dump(mode="json") == before, "confidence assessment does not mutate InspectionResultV1")
    check(first == second, "same input produces deterministic output")

    invalid = copy.deepcopy(cfg)
    invalid["detection"]["severe_low_confidence_threshold"] = 0.9
    try:
        validate_confidence_config(invalid)
    except ValueError:
        print("[OK] invalid confidence configuration fails explicitly")
    else:
        raise AssertionError("invalid confidence configuration was accepted")

    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    connection.row_factory = sqlite3.Row
    row = connection.execute("SELECT * FROM inference_records ORDER BY created_at DESC LIMIT 1").fetchone()
    connection.close()
    legacy = normalize_legacy_result(json.loads(row["result_json"]), dict(row))
    legacy_assessment = assess_inspection_confidence(legacy, cfg)
    check(legacy_assessment.assessment_version == "1.0", "historical InspectionResultV1 fixture remains assessable")

    print("CONFIDENCE ASSESSMENT V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
