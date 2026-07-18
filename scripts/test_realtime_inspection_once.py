"""Run one end-to-end realtime inspection test.

This script writes runtime artifacts by design and never writes to results/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "predictions"
SAMPLE_ID = "INSPECT-E2E-TEST"


def load_test_image() -> tuple[Image.Image, str, str]:
    for pattern in ("*_original.jpg", "*_original.png"):
        sample_paths = sorted(PREDICTION_DIR.glob(pattern))
        if sample_paths:
            sample_path = sample_paths[0]
            with Image.open(sample_path) as image:
                return image.convert("RGB"), sample_path.name, sample_path.relative_to(PROJECT_ROOT).as_posix()

    return Image.new("RGB", (512, 256), color=(128, 128, 128)), "generated_gray_image.png", "generated_gray_image"


def require(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        print(f"[OK] {message}")
    else:
        print(f"[FAILED] {message}")
        failures.append(message)


def file_exists(path_value: Any) -> bool:
    if not path_value:
        return False
    return Path(str(path_value)).exists()


def main() -> int:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.services.inference_service import run_realtime_inspection
    from src.services.storage_service import load_history

    image, original_filename, image_source = load_test_image()
    before_history_count = len(load_history())
    result = run_realtime_inspection(
        image,
        original_filename=original_filename,
        sample_id=SAMPLE_ID,
    )
    after_history = load_history()

    artifacts = result.get("artifacts") or {}
    features = result.get("features")
    risk_result = result.get("risk_result")
    report = result.get("report")
    markdown_report = result.get("markdown_report")
    failures: list[str] = []

    require(result.get("success") is True, "result success is True", failures)
    require(result.get("status") == "success", "result status is success", failures)
    require(bool(result.get("inspection_id")), "inspection_id exists", failures)
    require(isinstance(features, dict), "features is dict", failures)
    require(isinstance(risk_result, dict), "risk_result is dict", failures)
    require(isinstance(report, dict), "report is dict", failures)
    require(isinstance(markdown_report, str), "markdown_report is str", failures)
    require(file_exists(artifacts.get("uploaded_image")), "uploaded_image file exists", failures)
    require(file_exists(artifacts.get("pred_mask")), "pred_mask file exists", failures)
    require(file_exists(artifacts.get("overlay")), "overlay file exists", failures)
    require(file_exists(artifacts.get("report")), "report file exists", failures)

    risk_score = None if not isinstance(risk_result, dict) else risk_result.get("risk_score")
    risk_level = None if not isinstance(risk_result, dict) else risk_result.get("risk_level")
    require(isinstance(risk_score, (int, float)) and 0 <= risk_score <= 1, "risk_score in [0, 1]", failures)
    require(risk_level in {"low", "medium", "high"}, "risk_level is valid", failures)

    markdown_text = markdown_report if isinstance(markdown_report, str) else ""
    require("MaterialInspect AI 辅助质检报告" in markdown_text, "markdown title present", failures)
    require("边界声明" in markdown_text, "markdown boundary section present", failures)
    require("mm" not in markdown_text, "markdown does not contain mm", failures)
    require("μm" not in markdown_text, "markdown does not contain μm", failures)
    require(len(after_history) > before_history_count, "history record appended", failures)

    if after_history:
        latest_history = after_history[-1]
        require(latest_history.get("inspection_id") == result.get("inspection_id"), "history inspection_id matches", failures)
        for key in (
            "original_filename",
            "image_path",
            "pred_mask_path",
            "overlay_path",
            "report_path",
            "risk_score",
            "risk_level",
            "predicted_area_ratio",
            "connected_component_count",
            "created_at",
        ):
            require(key in latest_history, f"history contains {key}", failures)

    print("inspection_id:", result.get("inspection_id"))
    print("image_source:", image_source)
    print("pred_mask_path:", artifacts.get("pred_mask"))
    print("overlay_path:", artifacts.get("overlay"))
    print("report_path:", artifacts.get("report"))

    safe_features = features if isinstance(features, dict) else {}
    safe_risk = risk_result if isinstance(risk_result, dict) else {}
    print("predicted_area_ratio:", safe_features.get("predicted_area_ratio"))
    print("connected_component_count:", safe_features.get("connected_component_count"))
    print("max_component_area:", safe_features.get("max_component_area"))
    print("elongation_ratio:", safe_features.get("elongation_ratio"))
    print("risk_score:", safe_risk.get("risk_score"))
    print("risk_level:", safe_risk.get("risk_level"))

    if failures:
        print("END_TO_END_TEST_FAILED")
        return 1

    print("END_TO_END_TEST_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
