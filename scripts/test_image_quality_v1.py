"""In-memory checks for configurable image quality assessment and gating."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import image_quality_service, inference_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def encoded(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def assess(image: Image.Image, config: dict | None = None) -> dict:
    _, result = image_quality_service.decode_and_assess_image(encoded(image), "image/png", config=config)
    return result


def issue(result: dict, name: str) -> bool:
    return any(item["name"] == name and item["status"] in {"warning", "fail"} for item in result["checks"])


def record_count() -> int:
    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    count = connection.execute("SELECT COUNT(*) FROM inference_records").fetchone()[0]
    connection.close()
    return int(count)


def main() -> int:
    rng = np.random.default_rng(42)
    rgb = Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8), "RGB")
    gray = Image.fromarray(rng.integers(0, 256, size=(64, 64), dtype=np.uint8), "L")
    rgba = Image.fromarray(rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8), "RGBA")
    for image, mode in ((rgb, "RGB"), (gray, "L"), (rgba, "RGBA")):
        result = assess(image)
        check(result["evaluated"] and result["metrics"]["image_mode"] == mode, f"{mode} image evaluates safely")
        check(result["gate_decision"] in {"allow", "allow_with_warning"}, f"{mode} image is not hard rejected")

    for payload, label in ((b"", "empty"), (b"not an image", "non-image"), (b"\x89PNG\r\n\x1a\ncorrupt", "corrupt")):
        image, result = image_quality_service.decode_and_assess_image(payload, "image/png")
        check(image is None and result["gate_decision"] == "reject", f"{label} input is rejected")

    tiny_result = assess(Image.new("RGB", (8, 8), "gray"))
    check(tiny_result["gate_decision"] == "reject" and issue(tiny_result, "dimensions"), "undersized image is rejected")

    strict_config = image_quality_service._copy_config(image_quality_service.load_quality_config())
    strict_config["limits"]["max_pixel_count"] = 100
    _, oversized = image_quality_service.decode_and_assess_image(encoded(Image.new("RGB", (20, 20))), "image/png", config=strict_config)
    check(oversized["gate_decision"] == "reject" and "pixel_count" in oversized["issues"], "configured pixel limit rejects oversized image")

    black = assess(Image.new("RGB", (64, 64), "black"))
    white = assess(Image.new("RGB", (64, 64), "white"))
    check(issue(black, "dark_exposure"), "black image triggers underexposure warning")
    check(issue(white, "bright_exposure"), "white image triggers overexposure warning")
    check(black["gate_decision"] == "allow_with_warning" and white["gate_decision"] == "allow_with_warning", "exposure warnings do not block inference")

    low_contrast = assess(Image.new("RGB", (64, 64), (128, 128, 128)))
    blurred = assess(rgb.filter(ImageFilter.GaussianBlur(radius=10)))
    check(issue(low_contrast, "contrast"), "low-contrast image produces warning")
    check(issue(blurred, "sharpness"), "blurred image produces sharpness warning")
    check(0 <= float(rgb_result := assess(rgb)["score"]) <= 100, "provisional score is bounded to 0-100")

    raw = {"record_id": "REC_QUALITY_TEST", "yolo_available": True, "detector_used": "Detector", "defects": [], "quality": assess(rgb)}
    v1 = normalize_inspection_result(raw)
    check(v1.quality.assessment_version == "1.0" and v1.quality.gate_decision in {"allow", "allow_with_warning"}, "quality maps into InspectionResultV1")
    reloaded = type(v1).model_validate_json(json.dumps(inspection_result_to_dict(v1), ensure_ascii=False))
    check(reloaded.quality == v1.quality, "V1 quality survives JSON round-trip")

    called = False
    original_detector = inference_service.run_current_detection
    def forbidden_detector(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("detector must not run")
    inference_service.run_current_detection = forbidden_detector
    try:
        try:
            inference_service.run_image_inference(encoded(Image.new("RGB", (8, 8))), "tiny.png", content_type="image/png")
        except inference_service.QualityGateRejected:
            pass
        else:
            raise AssertionError("quality gate did not reject tiny image")
    finally:
        inference_service.run_current_detection = original_detector
    check(not called, "hard reject does not call detection or segmentation orchestration")

    before = record_count()
    with TestClient(create_app()) as client:
        response = client.post("/api/image-quality/assess", files={"file": ("sample.png", encoded(rgb), "image/png")})
        check(response.status_code == 200 and response.json()["data"]["assessment_version"] == "1.0", "standalone quality API returns typed assessment")
        rejected = client.post("/api/image-quality/assess", files={"file": ("tiny.png", encoded(Image.new("RGB", (8, 8))), "image/png")})
        check(rejected.status_code == 422 and rejected.json()["data"]["gate_decision"] == "reject", "standalone quality API returns clear 422 rejection")
        inference_rejected = client.post("/api/inference/image", files={"file": ("tiny.png", encoded(Image.new("RGB", (8, 8))), "image/png")})
        check(
            inference_rejected.status_code == 422
            and inference_rejected.json()["error_code"] == "IMAGE_QUALITY_BLOCKED"
            and inference_rejected.json()["quality"]["status"] == "reject",
            "inference API exposes the structured technical quality rejection",
        )
        openapi = client.get("/openapi.json").json()
        check("ImageQualityApiResponse" in json.dumps(openapi["paths"]["/api/image-quality/assess"]), "OpenAPI declares quality response model")
    check(record_count() == before, "quality API creates no inference record")

    print("IMAGE QUALITY V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
