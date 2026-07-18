"""Competition-demo preflight checks. This script never trains or activates a model."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_DIR = PROJECT_ROOT / "storage"
DATABASE_PATH = STORAGE_DIR / "materialinspect.sqlite3"
REQUIRED_TABLES = {
    "images", "models", "datasets", "inference_records", "reports",
    "review_tasks", "review_events", "case_candidates", "case_candidate_events",
    "cases", "case_versions", "case_events", "patchcore_samples",
    "patchcore_sample_events", "patchcore_experiment_runs",
}


def result(name: str, ok: bool, detail: str, *, required: bool = True, data: Any = None) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "required": required, "detail": detail, "data": data}


def import_check(module: str, label: str) -> dict[str, Any]:
    try:
        loaded = importlib.import_module(module)
        version = getattr(loaded, "__version__", "已安装")
        return result(label, True, str(version))
    except Exception as exc:  # noqa: BLE001 - report the actual local import failure
        return result(label, False, f"导入失败：{exc}")


def writable_directory(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".preflight-", dir=path, delete=False) as handle:
            probe = Path(handle.name)
        probe.unlink()
        return True, str(path.relative_to(PROJECT_ROOT))
    except OSError as exc:
        return False, f"{path}: {exc}"


def port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def database_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from backend.app.database.sqlite import initialize_database

        initialize_database()
        with sqlite3.connect(DATABASE_PATH) as connection:
            integrity = str(connection.execute("PRAGMA quick_check").fetchone()[0])
            tables = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            missing = sorted(REQUIRED_TABLES - tables)
            connection.execute("CREATE TEMP TABLE preflight_write_probe(value TEXT)")
            connection.execute("INSERT INTO preflight_write_probe VALUES ('ok')")
        checks.append(result("SQLite 可读写", integrity == "ok", f"quick_check={integrity}; {DATABASE_PATH}"))
        checks.append(result("SQLite 初始化与迁移", not missing, "表结构完整" if not missing else f"缺少表：{', '.join(missing)}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(result("SQLite 初始化与迁移", False, f"失败：{exc}"))
    return checks


def model_checks() -> list[dict[str, Any]]:
    config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        return [result("模型配置", False, f"读取失败：{exc}")]

    models = config.get("models") or {}
    active_id = str(config.get("active_model") or "")
    detector = models.get(active_id) if isinstance(models, dict) else None
    detector_path = PROJECT_ROOT / str((detector or {}).get("weights_path") or "")
    segmenter = models.get(str(config.get("active_segmenter") or "")) if isinstance(models, dict) else None
    segmenter_path = PROJECT_ROOT / str((segmenter or {}).get("weights_path") or "")
    checks = [
        result("YOLO active 配置", bool(detector) and (detector or {}).get("enabled") is True, f"active_model={active_id or '未配置'}"),
        result("YOLO 权重", detector_path.is_file(), str(detector_path.relative_to(PROJECT_ROOT)) if detector_path != PROJECT_ROOT else "未配置"),
        result("分割模型", bool(segmenter) and segmenter_path.is_file(), f"{config.get('active_segmenter')}: {segmenter_path.relative_to(PROJECT_ROOT) if segmenter_path != PROJECT_ROOT else '未配置'}"),
        result("正式 PatchCore 隔离", not config.get("active_anomaly_detector"), "active_anomaly_detector=null；正式链路不运行PatchCore"),
    ]
    try:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.row_factory = sqlite3.Row
            active_detectors = connection.execute(
                "SELECT id FROM models WHERE is_active=1 AND task_type IN ('detection','object_detection')"
            ).fetchall()
            active_patchcore = connection.execute(
                "SELECT id FROM models WHERE is_active=1 AND task_type='anomaly_detection'"
            ).fetchall()
            experiments = connection.execute(
                "SELECT id,status,validated,is_active FROM models WHERE task_type='anomaly_detection' AND status='experimental'"
            ).fetchall()
        checks.append(result("YOLO 注册状态", len(active_detectors) == 1 and active_detectors[0][0] == active_id, f"active={','.join(row[0] for row in active_detectors) or '无'}"))
        checks.append(result("PatchCore 正式模型状态", not active_patchcore, f"active={','.join(row[0] for row in active_patchcore) or '无'}"))
        unsafe = [row["id"] for row in experiments if row["validated"] or row["is_active"]]
        checks.append(result("PatchCore 实验隔离", not unsafe, f"experimental={len(experiments)}；均未验证且未激活" if not unsafe else f"隔离异常：{','.join(unsafe)}"))
    except sqlite3.Error as exc:
        checks.append(result("模型注册状态", False, f"SQLite 查询失败：{exc}"))
    return checks


def run(backend_port: int, frontend_port: int, check_ports: bool) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append(result("Python 版本", sys.version_info >= (3, 10), sys.version.split()[0]))
    for module, label in (("torch", "Torch"), ("fastapi", "FastAPI"), ("uvicorn", "Uvicorn"), ("ultralytics", "Ultralytics"), ("PIL", "Pillow"), ("yaml", "PyYAML")):
        checks.append(import_check(module, label))
    try:
        import torch
        cuda = torch.cuda.is_available()
        detail = f"available={cuda}" + (f"; {torch.cuda.get_device_name(0)}" if cuda else "; 将使用CPU")
        checks.append(result("CUDA 状态", True, detail, required=False))
    except Exception as exc:  # noqa: BLE001
        checks.append(result("CUDA 状态", True, f"无法读取：{exc}", required=False))
    for relative in ("storage", "storage/uploads", "storage/outputs", "storage/reports", "runtime", "runtime/logs"):
        ok, detail = writable_directory(PROJECT_ROOT / relative)
        checks.append(result(f"目录可写 {relative}", ok, detail))
    frontend = PROJECT_ROOT / "frontend"
    checks.append(result("前端目录", (frontend / "index.html").is_file() and (frontend / "src" / "main.js").is_file(), str(frontend)))
    checks.extend(database_checks())
    checks.extend(model_checks())
    if check_ports:
        checks.append(result(f"后端端口 {backend_port}", port_available(backend_port), "可用" if port_available(backend_port) else "已被占用"))
        checks.append(result(f"前端端口 {frontend_port}", port_available(frontend_port), "可用" if port_available(frontend_port) else "已被占用"))
    failed = [item for item in checks if item["required"] and not item["ok"]]
    return {"ok": not failed, "project_root": str(PROJECT_ROOT), "checks": checks, "failed_count": len(failed)}


def main() -> int:
    parser = argparse.ArgumentParser(description="MaterialInspect 比赛演示启动前检查")
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=5173)
    parser.add_argument("--skip-port-check", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run(args.backend_port, args.frontend_port, not args.skip_port_check)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for item in report["checks"]:
            marker = "通过" if item["ok"] else ("提示" if not item["required"] else "失败")
            print(f"[{marker}] {item['name']}：{item['detail']}")
        print("启动前检查通过。" if report["ok"] else f"启动前检查失败：{report['failed_count']} 项必须检查未通过。")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
