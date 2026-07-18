"""Initialize persistent deployment state and emit safe startup diagnostics."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.detection.yolo_detector import get_yolo_status  # noqa: E402
from backend.app.database.sqlite import initialize_database  # noqa: E402
from backend.app.utils.paths import (  # noqa: E402
    DATABASE_PATH,
    DATASETS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    RUNTIME_DIR,
    STORAGE_DIR,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from src.services.segmentation_service import get_segmentation_model_status  # noqa: E402


LOGGER = logging.getLogger("materialinspect.bootstrap")


def bootstrap() -> dict[str, object]:
    """Create storage, initialize SQLite, and report real model readiness."""
    ensure_storage_dirs()
    for directory in (MODELS_DIR, DATASETS_DIR, UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR, RUNTIME_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    LOGGER.info("storage root ready: %s", STORAGE_DIR)
    LOGGER.info("runtime directory ready: %s", RUNTIME_DIR)
    initialize_database()
    LOGGER.info("SQLite database ready: %s", DATABASE_PATH)

    detector = get_yolo_status()
    segmenter = get_segmentation_model_status()
    detector_ready = bool(detector.get("yolo_available"))
    segmenter_ready = bool(segmenter.get("implementation_ready"))
    if detector_ready:
        LOGGER.info("target detection weights: configured")
    else:
        LOGGER.warning("target detection weights: 模型权重未配置")
    if segmenter_ready:
        LOGGER.info("segmentation model weights: configured")
    else:
        LOGGER.warning("segmentation model weights: 模型权重未配置")
    if not detector_ready and not segmenter_ready:
        LOGGER.warning("management UI will start, but inference will return an explicit error; mock inference remains disabled")

    return {
        "database_ready": DATABASE_PATH.is_file(),
        "detector_ready": detector_ready,
        "segmenter_ready": segmenter_ready,
        "model_weights_status": "模型权重已配置" if detector_ready and segmenter_ready else "模型权重未配置",
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[deployment-bootstrap] %(levelname)s %(message)s")
    try:
        bootstrap()
    except Exception:  # noqa: BLE001
        LOGGER.exception("deployment bootstrap failed")
        return 1
    LOGGER.info("deployment bootstrap completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
