"""Central filesystem paths for the backend."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _configured_storage_root() -> Path:
    raw = os.getenv("MATERIALINSPECT_STORAGE_ROOT", "").strip()
    return Path(raw).expanduser().resolve() if raw else PROJECT_ROOT / "storage"


STORAGE_DIR = _configured_storage_root()
RUNTIME_DIR = STORAGE_DIR / "runtime" if os.getenv("MATERIALINSPECT_STORAGE_ROOT", "").strip() else PROJECT_ROOT / "runtime"
UPLOADS_DIR = STORAGE_DIR / "uploads"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
REPORTS_DIR = STORAGE_DIR / "reports"
MODELS_DIR = STORAGE_DIR / "models"
DATASETS_DIR = STORAGE_DIR / "datasets"
HARD_CASES_DIR = DATASETS_DIR / "hard_cases"
DATABASE_PATH = STORAGE_DIR / "materialinspect.sqlite3"


def ensure_storage_dirs() -> None:
    """Create local storage folders used by the MVP platform."""
    for directory in [STORAGE_DIR, UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR, MODELS_DIR, DATASETS_DIR, HARD_CASES_DIR, RUNTIME_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve configured storage/runtime paths while preserving local defaults."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    parts = candidate.parts
    if parts and parts[0].lower() == "storage":
        return STORAGE_DIR.joinpath(*parts[1:])
    if parts and parts[0].lower() == "runtime":
        return RUNTIME_DIR.joinpath(*parts[1:])
    return PROJECT_ROOT / candidate


def storage_reference(path: str | Path) -> str:
    """Return a stable storage/... reference for a path in the storage root."""
    relative = Path(path).resolve().relative_to(STORAGE_DIR.resolve())
    return (Path("storage") / relative).as_posix()


def path_to_url(path: str | Path) -> str:
    """Convert a local path under the project root to a browser URL."""
    resolved = Path(path).resolve()
    try:
        relative_storage = resolved.relative_to(STORAGE_DIR.resolve())
    except ValueError:
        pass
    else:
        return "/storage/" + relative_storage.as_posix()
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return resolved.as_posix()
    return "/" + relative.as_posix()
