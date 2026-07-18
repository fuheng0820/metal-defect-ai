"""Run a small batch realtime inspection test.

This script writes runtime artifacts by design and never writes to results/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "predictions"
SAMPLE_IDS = [
    "BATCH-E2E-TEST-001",
    "BATCH-E2E-TEST-002",
    "BATCH-E2E-TEST-003",
]


def load_test_images() -> list[tuple[Image.Image, str, str]]:
    sample_paths: list[Path] = []
    for pattern in ("*_original.jpg", "*_original.png"):
        sample_paths.extend(sorted(PREDICTION_DIR.glob(pattern)))
    sample_paths = sample_paths[:3]

    loaded: list[tuple[Image.Image, str, str]] = []
    for sample_path in sample_paths:
        with Image.open(sample_path) as image:
            loaded.append(
                (
                    image.convert("RGB"),
                    sample_path.name,
                    sample_path.relative_to(PROJECT_ROOT).as_posix(),
                )
            )

    while len(loaded) < 3:
        generated_index = len(loaded) + 1
        image = Image.new("RGB", (512, 256), color=(96 + generated_index * 24, 96, 96))
        filename = f"generated_batch_test_{generated_index:03d}.png"
        loaded.append((image, filename, "generated_test_image"))

    return loaded


def file_exists(path_value: Any) -> bool:
    if not path_value:
        return False
    return Path(str(path_value)).exists()


def require(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        print(f"[OK] {message}")
    else:
        print(f"[FAILED] {message}")
        failures.append(message)


def validate_success_result(result: dict[str, Any], failures: list[str]) -> None:
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    features = result.get("features")
    risk_result = result.get("risk_result")
    report = result.get("report")
    markdown_report = result.get("markdown_report")

    require(file_exists(artifacts.get("uploaded_image")), "uploaded_image file exists", failures)
    require(file_exists(artifacts.get("pred_mask")), "pred_mask file exists", failures)
    require(file_exists(artifacts.get("overlay")), "overlay file exists", failures)
    require(file_exists(artifacts.get("report")), "report file exists", failures)
    require(isinstance(features, dict), "features is dict", failures)
    require(isinstance(risk_result, dict), "risk_result is dict", failures)
    require(isinstance(report, dict), "report is dict", failures)
    require(isinstance(markdown_report, str), "markdown_report is str", failures)

    safe_risk = risk_result if isinstance(risk_result, dict) else {}
    risk_score = safe_risk.get("risk_score")
    risk_level = safe_risk.get("risk_level")
    require(isinstance(risk_score, (int, float)) and 0 <= risk_score <= 1, "risk_score in [0, 1]", failures)
    require(risk_level in {"low", "medium", "high"}, "risk_level is valid", failures)

    markdown_text = markdown_report if isinstance(markdown_report, str) else ""
    require("MaterialInspect AI 辅助质检报告" in markdown_text, "markdown title present", failures)
    require("边界声明" in markdown_text, "markdown boundary section present", failures)
    require("mm" not in markdown_text, "markdown does not contain mm", failures)
    require("μm" not in markdown_text, "markdown does not contain μm", failures)


def main() -> int:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.services.inference_service import run_realtime_inspection

    images = load_test_images()
    results: list[dict[str, Any]] = []
    failures: list[str] = []

    for index, (image, filename, source) in enumerate(images, start=1):
        sample_id = SAMPLE_IDS[index - 1]
        print(f"running: {sample_id} source={source}")
        try:
            result = run_realtime_inspection(
                image,
                original_filename=filename,
                sample_id=sample_id,
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "success": False,
                "status": "exception",
                "inspection_id": sample_id,
                "message": str(exc),
            }

        require("success" in result, f"{sample_id} has success field", failures)
        results.append(result)

    success_results = [result for result in results if result.get("success") is True]
    require(bool(success_results), "at least one batch item success=True", failures)
    for result in success_results:
        validate_success_result(result, failures)

    print("total:", len(results))
    print("success_count:", len(success_results))
    print("failure_count:", len(results) - len(success_results))
    for result in results:
        safe_risk = result.get("risk_result") if isinstance(result.get("risk_result"), dict) else {}
        safe_artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
        print("inspection_id:", result.get("inspection_id"))
        print("risk_level:", safe_risk.get("risk_level"))
        print("risk_score:", safe_risk.get("risk_score"))
        print("report_path:", safe_artifacts.get("report"))
        print("status:", result.get("status"))
        print("message:", result.get("message"))

    if failures:
        print("BATCH_INSPECTION_TEST_FAILED")
        return 1

    print("BATCH_INSPECTION_TEST_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
