"""Central filesystem paths for the backend."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_DIR = PROJECT_ROOT / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
REPORTS_DIR = STORAGE_DIR / "reports"
MODELS_DIR = STORAGE_DIR / "models"
DATASETS_DIR = STORAGE_DIR / "datasets"
HARD_CASES_DIR = DATASETS_DIR / "hard_cases"
DATABASE_PATH = STORAGE_DIR / "materialinspect.sqlite3"


def ensure_storage_dirs() -> None:
    """Create local storage folders used by the MVP platform."""
    for directory in [STORAGE_DIR, UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR, MODELS_DIR, DATASETS_DIR, HARD_CASES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def path_to_url(path: str | Path) -> str:
    """Convert a local path under the project root to a browser URL."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return resolved.as_posix()
    return "/" + relative.as_posix()
