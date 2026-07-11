"""Runtime storage helpers for uploaded inspection artifacts.

This module only manages local files under runtime/. It does not load models,
run inference, create synthetic masks, or assign risk levels.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
UPLOADS_DIR = RUNTIME_DIR / "uploads"
PREDICTIONS_DIR = RUNTIME_DIR / "predictions"
REPORTS_DIR = RUNTIME_DIR / "reports"
HISTORY_DIR = RUNTIME_DIR / "history"
HISTORY_FILE = HISTORY_DIR / "inspection_history.jsonl"

RUNTIME_SUBDIRS = [
    UPLOADS_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    HISTORY_DIR,
]

SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
ALLOWED_REPORT_SUFFIXES = {"md", "txt", "json"}


def ensure_runtime_dirs() -> None:
    """Ensure the runtime storage directories exist."""
    for directory in RUNTIME_SUBDIRS:
        directory.mkdir(parents=True, exist_ok=True)


def create_inspection_id(prefix: str = "INSPECT") -> str:
    """Create a local unique inspection identifier."""
    safe_prefix = sanitize_filename(prefix).upper() or "INSPECT"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    random_suffix = uuid.uuid4().hex[:6]
    return f"{safe_prefix}-{timestamp}-{random_suffix}"


def sanitize_filename(filename: str) -> str:
    """Return a path-safe filename using only letters, digits, dot, underscore, and hyphen."""
    raw_name = str(filename or "").replace("\\", "/").split("/")[-1]
    safe_name = SAFE_FILENAME_PATTERN.sub("_", raw_name).strip("._-")
    if not safe_name:
        return "uploaded_image"
    return safe_name


def save_uploaded_image(
    image: Image.Image,
    inspection_id: str,
    original_filename: str | None = None,
) -> dict[str, Any]:
    """Save an uploaded image as a normalized PNG without running inference."""
    ensure_runtime_dirs()
    upload_dir = UPLOADS_DIR / sanitize_filename(inspection_id)
    upload_dir.mkdir(parents=True, exist_ok=True)

    original_mode = getattr(image, "mode", "")
    normalized_image = image if original_mode == "RGB" else image.convert("RGB")
    image_path = upload_dir / "original.png"
    normalized_image.save(image_path, format="PNG")

    width, height = normalized_image.size
    safe_original_filename = (
        sanitize_filename(original_filename) if original_filename is not None else None
    )

    return {
        "inspection_id": inspection_id,
        "upload_dir": str(upload_dir),
        "image_path": str(image_path),
        "original_filename": safe_original_filename,
        "width": width,
        "height": height,
        "mode": normalized_image.mode,
        "original_mode": original_mode,
    }


def save_prediction_artifacts(
    inspection_id: str,
    pred_mask: Image.Image | None = None,
    overlay_image: Image.Image | None = None,
) -> dict[str, Any]:
    """Save explicitly provided prediction artifacts without fabricating missing files."""
    ensure_runtime_dirs()
    prediction_dir = PREDICTIONS_DIR / sanitize_filename(inspection_id)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    pred_mask_path = None
    overlay_path = None

    if pred_mask is not None:
        pred_mask_path = prediction_dir / "pred_mask.png"
        pred_mask.save(pred_mask_path, format="PNG")

    if overlay_image is not None:
        overlay_path = prediction_dir / "overlay.png"
        overlay_image.save(overlay_path, format="PNG")

    return {
        "inspection_id": inspection_id,
        "prediction_dir": str(prediction_dir),
        "pred_mask_path": str(pred_mask_path) if pred_mask_path else None,
        "overlay_path": str(overlay_path) if overlay_path else None,
    }


def save_report_text(inspection_id: str, report_text: str, suffix: str = "md") -> dict[str, Any]:
    """Save report text under runtime/reports for an inspection."""
    normalized_suffix = suffix.lower().lstrip(".")
    if normalized_suffix not in ALLOWED_REPORT_SUFFIXES:
        allowed = ", ".join(sorted(ALLOWED_REPORT_SUFFIXES))
        raise ValueError(f"Unsupported report suffix: {suffix}. Allowed: {allowed}")

    ensure_runtime_dirs()
    report_dir = REPORTS_DIR / sanitize_filename(inspection_id)
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / f"inspection_report.{normalized_suffix}"
    report_path.write_text(str(report_text), encoding="utf-8")

    return {
        "inspection_id": inspection_id,
        "report_dir": str(report_dir),
        "report_path": str(report_path),
        "suffix": normalized_suffix,
    }


def append_history_record(record: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON-serializable inspection record to the runtime history file."""
    ensure_runtime_dirs()
    safe_record = _to_jsonable(record)
    safe_record.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))

    with HISTORY_FILE.open("a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(safe_record, ensure_ascii=False) + "\n")

    return safe_record


def load_history(limit: int | None = None) -> list[dict[str, Any]]:
    """Load inspection history records, skipping malformed JSONL rows."""
    if not HISTORY_FILE.exists():
        return []

    records: list[dict[str, Any]] = []
    with HISTORY_FILE.open("r", encoding="utf-8") as history_file:
        for line in history_file:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)

    if limit is None:
        return records
    if limit <= 0:
        return []
    return records[-limit:]


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
