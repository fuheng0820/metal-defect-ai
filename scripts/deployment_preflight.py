"""Safe deployment readiness checks for the Railway single-service build."""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import sys
import tempfile
import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.detection.yolo_detector import get_yolo_status  # noqa: E402
from backend.app.utils.paths import DATABASE_PATH, STORAGE_DIR, ensure_storage_dirs  # noqa: E402
from src.services.segmentation_service import get_segmentation_model_status  # noqa: E402


FAILURES: list[str] = []
WARNINGS: list[str] = []


def report(label: str, ok: bool, detail: str, *, warning: bool = False) -> None:
    state = "OK" if ok else ("WARN" if warning else "FAIL")
    print(f"[{state}] {label}: {detail}")
    if not ok:
        (WARNINGS if warning else FAILURES).append(f"{label}: {detail}")


def check_modules() -> None:
    modules = ("fastapi", "uvicorn", "yaml", "PIL", "numpy", "torch", "torchvision", "ultralytics", "multipart")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    report("Python modules", not missing, "all required modules are discoverable" if not missing else f"missing: {', '.join(missing)}")


def check_paths_and_config() -> None:
    frontend = PROJECT_ROOT / "frontend"
    report("Frontend", (frontend / "index.html").is_file() and (frontend / "src" / "main.js").is_file(), str(frontend))
    report("FastAPI entry", (PROJECT_ROOT / "scripts" / "public_preview.py").is_file(), "scripts.public_preview:app")
    report("Dockerfile", (PROJECT_ROOT / "Dockerfile").is_file(), "Dockerfile")
    railway = PROJECT_ROOT / "railway.toml"
    try:
        config = tomllib.loads(railway.read_text(encoding="utf-8"))
        build = config.get("build") or {}
        deploy = config.get("deploy") or {}
        valid = (
            build.get("builder") == "DOCKERFILE"
            and build.get("dockerfilePath") == "Dockerfile"
            and deploy.get("healthcheckPath") == "/api/system/health"
            and int(deploy.get("healthcheckTimeout", 0)) >= 60
            and "scripts.public_preview:app" in str(deploy.get("startCommand", ""))
        )
    except (OSError, tomllib.TOMLDecodeError):
        valid = False
    report("Railway config", valid, "railway.toml uses Dockerfile and /api/system/health")


def check_storage_and_database() -> None:
    try:
        ensure_storage_dirs()
        with tempfile.NamedTemporaryFile(prefix="preflight-", dir=STORAGE_DIR, delete=True):
            pass
        connection = sqlite3.connect(DATABASE_PATH)
        try:
            connection.execute("PRAGMA schema_version").fetchone()
        finally:
            connection.close()
        with tempfile.TemporaryDirectory(prefix="preflight-sqlite-", dir=STORAGE_DIR) as directory:
            connection = sqlite3.connect(Path(directory) / "writable.sqlite3")
            try:
                connection.execute("CREATE TABLE writable_check (id INTEGER)")
                connection.execute("INSERT INTO writable_check VALUES (1)")
                connection.commit()
            finally:
                connection.close()
    except (OSError, sqlite3.Error) as exc:
        report("Storage/SQLite", False, f"not writable ({type(exc).__name__})")
    else:
        report("Storage/SQLite", True, f"writable storage root: {STORAGE_DIR}")


def check_models() -> None:
    detector = get_yolo_status()
    segmenter = get_segmentation_model_status()
    report("Target detection weights", bool(detector.get("yolo_available")), "configured" if detector.get("yolo_available") else "模型权重未配置", warning=True)
    report("Segmentation weights", bool(segmenter.get("implementation_ready")), "configured" if segmenter.get("implementation_ready") else "模型权重未配置", warning=True)


def check_environment() -> None:
    user_set = bool(os.getenv("MATERIALINSPECT_PREVIEW_USER", "").strip())
    password_set = bool(os.getenv("MATERIALINSPECT_PREVIEW_PASSWORD", ""))
    railway_runtime = bool(os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RAILWAY_SERVICE_ID"))
    auth_ready = user_set and password_set
    report("Basic Auth", auth_ready, "username and password are configured" if auth_ready else "variables are not both configured", warning=not railway_runtime)

    raw_mock = os.getenv("MATERIALINSPECT_ALLOW_MOCK_FALLBACK", "false").strip().lower()
    mock_disabled = raw_mock in {"", "0", "false", "no", "off"}
    report("Mock fallback", mock_disabled, "disabled" if mock_disabled else "must be false")
    report("DeepSeek API", bool(os.getenv("DEEPSEEK_API_KEY")), "configured" if os.getenv("DEEPSEEK_API_KEY") else "not configured (optional)", warning=True)


def main() -> int:
    print("MaterialInspect deployment preflight (secret values are never printed)")
    check_modules()
    check_paths_and_config()
    check_storage_and_database()
    check_models()
    check_environment()
    print(f"Preflight summary: failures={len(FAILURES)}, warnings={len(WARNINGS)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
