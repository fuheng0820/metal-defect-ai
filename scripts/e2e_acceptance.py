"""Live end-to-end acceptance for the competition demo; no model training or activation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_STATE = PROJECT_ROOT / "runtime" / "demo_session.json"
REPORT_PATH = PROJECT_ROOT / "runtime" / "acceptance" / "last_e2e_acceptance.json"


class AcceptanceFailure(RuntimeError):
    pass


def check(response: httpx.Response, label: str, expected: int = 200) -> Any:
    if response.status_code != expected:
        raise AcceptanceFailure(f"{label}: HTTP {response.status_code}: {response.text[:500]}")
    payload = response.json()
    if payload.get("success") is not True:
        raise AcceptanceFailure(f"{label}: success=false: {payload.get('message')}")
    return payload.get("data")


def load_demo_state() -> dict[str, Any]:
    if not DEMO_STATE.is_file():
        raise AcceptanceFailure("未建立演示会话；请使用 start_local_platform.ps1 -Demo 启动。")
    state = json.loads(DEMO_STATE.read_text(encoding="utf-8"))
    if state.get("status") != "active":
        raise AcceptanceFailure("演示会话不是active状态。")
    return state


def run(base_url: str, include_inference: bool, include_patchcore: bool) -> dict[str, Any]:
    state = load_demo_state()
    steps: list[dict[str, Any]] = []
    created: dict[str, str] = {}
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=120.0) as client:
        health = check(client.get("/api/system/health"), "系统健康")
        steps.append({"step": "system_health", "ok": health.get("status") == "ok", "data": health})
        if health.get("status") != "ok":
            raise AcceptanceFailure("系统健康状态不是ok。")

        models = check(client.get("/api/models"), "模型注册表")
        active_detectors = [row for row in models if row.get("is_active") and row.get("task_type") in ("detection", "object_detection")]
        active_patchcore = [row for row in models if row.get("is_active") and row.get("task_type") == "anomaly_detection"]
        if len(active_detectors) != 1 or active_patchcore:
            raise AcceptanceFailure("模型激活状态不符合正式链路安全约束。")
        steps.append({"step": "model_isolation", "ok": True, "active_detector": active_detectors[0]["id"], "active_patchcore": None})

        if include_inference:
            image_path = Path(str((state.get("assets") or {}).get("formal_inspection") or ""))
            if not image_path.is_file():
                raise AcceptanceFailure("演示正式检测图片不存在。")
            with image_path.open("rb") as handle:
                inference = check(
                    client.post("/api/inference/image", files={"file": (image_path.name, handle, "image/jpeg")}, data={"mode": "fast"}),
                    "正式检测",
                )
            if inference.get("is_mock") is not False:
                raise AcceptanceFailure("正式检测返回了mock结果，验收终止。")
            record_id = str(inference["record_id"])
            created["record_id"] = record_id
            inspection = check(client.get(f"/api/records/{record_id}/inspection-result"), "版本化检测结果")
            if inspection.get("schema_version") != "1.0":
                raise AcceptanceFailure("检测结果缺少schema_version=1.0。")
            report = client.get(f"/api/reports/{record_id}/html")
            if report.status_code != 200 or "text/html" not in report.headers.get("content-type", ""):
                raise AcceptanceFailure(f"HTML报告不可访问：HTTP {report.status_code}")
            reviews = check(client.get("/api/reviews", params={"record_id": record_id}), "自动复核路由查询")
            steps.append({
                "step": "formal_inspection",
                "ok": True,
                "record_id": record_id,
                "schema_version": inspection.get("schema_version"),
                "report_status": report.status_code,
                "review_task_count": reviews.get("total", 0),
                "is_mock": inference.get("is_mock"),
            })

        chain_checks = {
            "reviews": check(client.get("/api/reviews", params={"limit": 5}), "复核队列"),
            "case_candidates": check(client.get("/api/case-candidates", params={"limit": 5}), "案例候选"),
            "cases": check(client.get("/api/cases", params={"limit": 5}), "正式案例库"),
        }
        steps.append({"step": "human_review_case_chain", "ok": True, "counts": {key: value.get("total", 0) for key, value in chain_checks.items()}})

        experiment_models = check(client.get("/api/patchcore-experiments/models"), "PatchCore实验模型")
        experimental_items = experiment_models.get("items") or []
        if not experimental_items:
            raise AcceptanceFailure("没有可用的隔离PatchCore实验模型。")
        model = experimental_items[0]
        if model.get("active") or model.get("validated") or not model.get("activation_blocked"):
            raise AcceptanceFailure("PatchCore实验模型隔离标记不安全。")
        if include_patchcore:
            image_path = Path(str((state.get("assets") or {}).get("patchcore_experiment") or ""))
            if not image_path.is_file():
                image_path = Path(str((state.get("assets") or {}).get("formal_inspection") or ""))
            with image_path.open("rb") as handle:
                run_data = check(
                    client.post(
                        "/api/patchcore-experiments/infer",
                        files={"image": (image_path.name, handle, "image/png")},
                        data={"model_id": model["model_id"]},
                    ),
                    "PatchCore隔离实验",
                )
            created["patchcore_run_id"] = str(run_data["run_id"])
            steps.append({"step": "patchcore_isolated_experiment", "ok": run_data.get("status") == "succeeded", "run_id": run_data["run_id"], "provisional": run_data.get("provisional"), "model_id": model["model_id"]})
        else:
            steps.append({"step": "patchcore_isolation_contract", "ok": True, "model_id": model["model_id"]})

    return {
        "ok": all(step.get("ok") for step in steps),
        "session_id": state.get("session_id"),
        "base_url": base_url,
        "executed_at": datetime.now().isoformat(timespec="seconds"),
        "created": created,
        "steps": steps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="MaterialInspect全平台端到端验收")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--read-only", action="store_true", help="只检查接口与隔离契约，不创建检测/实验记录")
    parser.add_argument("--skip-patchcore-run", action="store_true")
    args = parser.parse_args()
    try:
        report = run(args.base_url, not args.read_only, not args.read_only and not args.skip_patchcore_run)
    except Exception as exc:  # noqa: BLE001
        report = {"ok": False, "executed_at": datetime.now().isoformat(timespec="seconds"), "error": str(exc)}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
