"""Create, inspect, and safely clean one local competition-demo session."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = PROJECT_ROOT / "runtime" / "demo_session.json"
TABLE_KEYS = {
    "images": "id",
    "inference_records": "record_id",
    "reports": "report_id",
    "hard_cases": "case_id",
    "review_tasks": "review_id",
    "review_events": "event_id",
    "case_candidates": "candidate_id",
    "case_candidate_events": "event_id",
    "cases": "case_id",
    "case_versions": "version_id",
    "case_events": "event_id",
    "patchcore_samples": "sample_id",
    "patchcore_sample_events": "event_id",
    "patchcore_experiment_runs": "run_id",
    "operation_logs": "log_id",
}
DELETE_ORDER = (
    "case_events", "case_versions", "cases", "case_candidate_events", "case_candidates",
    "review_events", "review_tasks", "patchcore_sample_events", "patchcore_samples",
    "patchcore_experiment_runs", "hard_cases", "reports", "images", "inference_records", "operation_logs",
)


def _backend():
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from backend.app.database.sqlite import get_connection, initialize_database

    initialize_database()
    return get_connection


def _read_state() -> dict[str, Any] | None:
    if not STATE_PATH.is_file():
        return None
    try:
        value = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _snapshot(connection: Any) -> dict[str, list[str]]:
    present = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    snapshot: dict[str, list[str]] = {}
    for table, key in TABLE_KEYS.items():
        snapshot[table] = sorted(str(row[0]) for row in connection.execute(f"SELECT {key} FROM {table}")) if table in present else []
    return snapshot


def _demo_assets() -> dict[str, str | None]:
    formal_candidates = sorted((PROJECT_ROOT / "storage" / "datasets" / "yolo_defect" / "images" / "test").glob("*"))
    patchcore_candidates = sorted((PROJECT_ROOT / "storage" / "uploads" / "patchcore_samples").glob("*/original*"))
    if not patchcore_candidates:
        patchcore_candidates = sorted((PROJECT_ROOT / "storage" / "datasets" / "patchcore").rglob("*.png"))
    return {
        "formal_inspection": str(formal_candidates[0]) if formal_candidates else None,
        "patchcore_experiment": str(patchcore_candidates[0]) if patchcore_candidates else None,
    }


def start() -> dict[str, Any]:
    current = _read_state()
    if current and current.get("status") == "active":
        return current
    get_connection = _backend()
    with get_connection() as connection:
        baseline = _snapshot(connection)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "session_id": f"DEMO_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}",
        "status": "active",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "ended_at": None,
        "baseline": baseline,
        "assets": _demo_assets(),
        "cleanup": None,
        "boundary": "演示会话只运行真实模型；PatchCore仅在实验室隔离运行，且不会激活。",
    }
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def status() -> dict[str, Any]:
    state = _read_state()
    if not state:
        return {"status": "inactive", "session_id": None, "created": {}}
    if state.get("status") != "active":
        return state
    get_connection = _backend()
    with get_connection() as connection:
        current = _snapshot(connection)
    baseline = state.get("baseline") or {}
    state["created"] = {table: sorted(set(ids) - set(baseline.get(table) or [])) for table, ids in current.items()}
    state["created_counts"] = {table: len(ids) for table, ids in state["created"].items() if ids}
    return state


def _safe_remove(directory: Path, allowed_root: Path) -> bool:
    resolved = directory.resolve()
    try:
        resolved.relative_to(allowed_root.resolve())
    except ValueError:
        return False
    if resolved == allowed_root.resolve() or not resolved.exists():
        return False
    shutil.rmtree(resolved)
    return True


def clean() -> dict[str, Any]:
    state = status()
    if state.get("status") != "active":
        return {"status": "inactive", "message": "没有活动的演示会话，无需清理。"}
    created = state.get("created") or {}
    get_connection = _backend()
    deleted: dict[str, int] = {}
    with get_connection() as connection:
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute("BEGIN IMMEDIATE")
        for table in DELETE_ORDER:
            ids = list(created.get(table) or [])
            if not ids:
                continue
            key = TABLE_KEYS[table]
            for start_at in range(0, len(ids), 300):
                chunk = ids[start_at : start_at + 300]
                marks = ",".join("?" for _ in chunk)
                connection.execute(f"DELETE FROM {table} WHERE {key} IN ({marks})", tuple(chunk))
            deleted[table] = len(ids)

    removed_dirs: list[str] = []
    for record_id in created.get("inference_records") or []:
        for root in (PROJECT_ROOT / "storage" / "uploads", PROJECT_ROOT / "storage" / "outputs", PROJECT_ROOT / "storage" / "reports"):
            if _safe_remove(root / record_id, root):
                removed_dirs.append(str((root / record_id).relative_to(PROJECT_ROOT)))
    for sample_id in created.get("patchcore_samples") or []:
        root = PROJECT_ROOT / "storage" / "uploads" / "patchcore_samples"
        if _safe_remove(root / sample_id, root):
            removed_dirs.append(str((root / sample_id).relative_to(PROJECT_ROOT)))
    for run_id in created.get("patchcore_experiment_runs") or []:
        root = PROJECT_ROOT / "storage" / "outputs" / "patchcore_experiments"
        if _safe_remove(root / run_id, root):
            removed_dirs.append(str((root / run_id).relative_to(PROJECT_ROOT)))

    state["status"] = "cleaned"
    state["ended_at"] = datetime.now().isoformat(timespec="seconds")
    state["cleanup"] = {"deleted_rows": deleted, "removed_directories": removed_dirs}
    state.pop("baseline", None)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="MaterialInspect 比赛演示会话管理")
    parser.add_argument("action", choices=("start", "status", "clean"))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    payload = {"start": start, "status": status, "clean": clean}[args.action]()
    if args.summary:
        payload = {
            "session_id": payload.get("session_id"),
            "status": payload.get("status"),
            "started_at": payload.get("started_at"),
            "ended_at": payload.get("ended_at"),
            "created_counts": payload.get("created_counts") or {},
            "cleanup": payload.get("cleanup"),
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
