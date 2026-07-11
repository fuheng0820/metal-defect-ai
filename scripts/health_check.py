"""Health check for the MaterialInspect AI competition MVP."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "AGENTS.md",
    "app/streamlit_app.py",
    "README.md",
    "docs/commercial_mvp_plan.md",
    "docs/product_v15_plan.md",
    "docs/segmentation_inference_audit.md",
    "runtime/.gitignore",
    "runtime/uploads/",
    "runtime/uploads/.gitkeep",
    "runtime/predictions/",
    "runtime/predictions/.gitkeep",
    "runtime/reports/",
    "runtime/reports/.gitkeep",
    "runtime/history/",
    "runtime/history/.gitkeep",
    "src/services/inference_service.py",
    "src/services/export_service.py",
    "src/services/storage_service.py",
    "src/services/quantification_service.py",
    "src/services/risk_service.py",
    "src/services/report_service.py",
    "src/services/segmentation_service.py",
    "scripts/audit_segmentation_inference.py",
    "scripts/test_realtime_segmentation_once.py",
    "scripts/test_realtime_inspection_once.py",
    "scripts/test_image_dimension_flow.py",
    "scripts/test_batch_inspection_once.py",
    "scripts/check_runtime_history.py",
    "results/gc10_yolo_baseline/predictions/",
    "results/severstal_segmentation_baseline/inspection_report.csv",
    "results/severstal_segmentation_baseline/predictions/",
]

REQUIRED_REPORT_FIELDS = [
    "image_id",
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
    "risk_score",
    "risk_level",
    "risk_reason",
    "material_interpretation",
    "process_risk_hint",
    "reinspection_suggestion",
]

REQUIRED_STORAGE_FUNCTIONS = [
    "ensure_runtime_dirs",
    "create_inspection_id",
    "sanitize_filename",
    "save_uploaded_image",
    "save_prediction_artifacts",
    "save_report_text",
    "append_history_record",
    "load_history",
]

REQUIRED_QUANTIFICATION_FUNCTIONS = [
    "normalize_mask",
    "quantify_mask",
    "summarize_quantification",
]

REQUIRED_RISK_FUNCTIONS = [
    "calculate_risk",
    "risk_level_to_zh",
    "explain_risk_result",
]

REQUIRED_REPORT_SERVICE_FUNCTIONS = [
    "translate_risk_reason",
    "build_material_interpretation",
    "build_process_risk_hint",
    "build_reinspection_suggestion",
    "build_boundary_statement",
    "build_realtime_report",
    "build_realtime_markdown_report",
]

REQUIRED_SEGMENTATION_FUNCTIONS = [
    "get_segmentation_model_status",
    "run_segmentation",
    "build_overlay_image",
]

REQUIRED_INFERENCE_FUNCTIONS = [
    "check_model_availability",
    "validate_realtime_dependencies",
    "run_realtime_inspection",
]

REQUIRED_STREAMLIT_UI_MARKERS = [
    "金属表面缺陷智能检测、量化表征与风险评估平台",
    "系统能力闭环",
    "Batch Analyze",
    "Realtime Reports",
    "Model & Limitations",
    "Demo Script",
    "答辩核心表达",
]


def check_required_paths() -> list[str]:
    missing: list[str] = []
    print("Checking required files and directories...")
    for relative_path in REQUIRED_PATHS:
        path = PROJECT_ROOT / relative_path
        if path.exists():
            print(f"[OK] {relative_path}")
        else:
            print(f"[MISSING] {relative_path}")
            missing.append(relative_path)
    return missing


def check_streamlit_app_compiles() -> list[str]:
    print("Checking Streamlit app syntax...")
    app_path = PROJECT_ROOT / "app/streamlit_app.py"
    try:
        source = app_path.read_text(encoding="utf-8")
        compile(source, str(app_path), "exec")
    except Exception as exc:  # noqa: BLE001
        issue = f"app/streamlit_app.py cannot be compiled: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    print("[OK] app/streamlit_app.py compiles")
    return []


def check_streamlit_product_ui_markers() -> list[str]:
    print("Checking Streamlit product UI markers...")
    app_path = PROJECT_ROOT / "app/streamlit_app.py"
    try:
        source = app_path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        issue = f"app/streamlit_app.py cannot be read for UI marker check: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    issues: list[str] = []
    for marker in REQUIRED_STREAMLIT_UI_MARKERS:
        if marker in source:
            print(f"[OK] UI marker present: {marker}")
        else:
            issue = f"missing Streamlit UI marker: {marker}"
            print(f"[FAILED] {issue}")
            issues.append(issue)
    return issues


def check_auxiliary_scripts_compile() -> list[str]:
    print("Checking auxiliary script syntax...")
    issues: list[str] = []
    script_paths = [
        PROJECT_ROOT / "scripts/audit_segmentation_inference.py",
        PROJECT_ROOT / "scripts/test_realtime_segmentation_once.py",
        PROJECT_ROOT / "scripts/test_realtime_inspection_once.py",
        PROJECT_ROOT / "scripts/test_image_dimension_flow.py",
        PROJECT_ROOT / "scripts/test_batch_inspection_once.py",
        PROJECT_ROOT / "scripts/check_runtime_history.py",
    ]
    for script_path in script_paths:
        relative_path = script_path.relative_to(PROJECT_ROOT).as_posix()
        try:
            source = script_path.read_text(encoding="utf-8")
            compile(source, str(script_path), "exec")
        except Exception as exc:  # noqa: BLE001
            issue = f"{relative_path} cannot be compiled: {exc}"
            print(f"[FAILED] {issue}")
            issues.append(issue)
        else:
            print(f"[OK] {relative_path} compiles")
    return issues


def check_inspection_report() -> list[str]:
    issues: list[str] = []
    report_path = PROJECT_ROOT / "results/severstal_segmentation_baseline/inspection_report.csv"
    print("Checking inspection_report.csv...")

    if not report_path.exists():
        issues.append("inspection_report.csv is missing")
        return issues

    try:
        report_df = pd.read_csv(report_path, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"inspection_report.csv cannot be read: {exc}")
        return issues

    print(f"[OK] inspection_report.csv readable, rows={len(report_df)}")

    missing_fields = [field for field in REQUIRED_REPORT_FIELDS if field not in report_df.columns]
    if missing_fields:
        for field in missing_fields:
            print(f"[MISSING FIELD] {field}")
        issues.extend(f"missing report field: {field}" for field in missing_fields)
    else:
        print("[OK] all required report fields present")

    return issues


def check_service_imports(
    module_name: str,
    required_functions: list[str],
    label: str,
) -> tuple[object | None, list[str]]:
    issues: list[str] = []
    print(f"Checking {label} imports...")

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        service_module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        issue = f"{label} cannot be imported: {exc}"
        print(f"[IMPORT ERROR] {issue}")
        return None, [issue]

    for function_name in required_functions:
        function = getattr(service_module, function_name, None)
        if callable(function):
            print(f"[OK] {label}.{function_name}")
        else:
            print(f"[MISSING FUNCTION] {label}.{function_name}")
            issues.append(f"missing {label} function: {function_name}")

    return service_module, issues


def check_storage_service_imports() -> list[str]:
    _, issues = check_service_imports(
        "src.services.storage_service",
        REQUIRED_STORAGE_FUNCTIONS,
        "storage_service",
    )
    return issues


def check_quantification_and_risk_memory_test() -> list[str]:
    issues: list[str] = []
    quantification_service, quantification_issues = check_service_imports(
        "src.services.quantification_service",
        REQUIRED_QUANTIFICATION_FUNCTIONS,
        "quantification_service",
    )
    risk_service, risk_issues = check_service_imports(
        "src.services.risk_service",
        REQUIRED_RISK_FUNCTIONS,
        "risk_service",
    )
    issues.extend(quantification_issues)
    issues.extend(risk_issues)
    if issues:
        return issues

    print("Running in-memory quantification and risk test...")
    test_mask = np.zeros((10, 10), dtype=np.uint8)
    test_mask[0:2, 0:3] = 1
    test_mask[9, 5:10] = 1

    try:
        features = quantification_service.quantify_mask(test_mask)
    except Exception as exc:  # noqa: BLE001
        issue = f"quantify_mask memory test failed: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    quantification_checks = {
        "predicted_area_ratio > 0": features.get("predicted_area_ratio", 0) > 0,
        "connected_component_count >= 2": features.get("connected_component_count", 0) >= 2,
        "max_component_area > 0": features.get("max_component_area", 0) > 0,
    }
    for check_name, passed in quantification_checks.items():
        if passed:
            print(f"[OK] quantification memory test: {check_name}")
        else:
            print(f"[FAILED] quantification memory test: {check_name}")
            issues.append(f"quantification memory test failed: {check_name}")

    try:
        risk_result = risk_service.calculate_risk(features)
    except Exception as exc:  # noqa: BLE001
        issue = f"calculate_risk memory test failed: {exc}"
        print(f"[FAILED] {issue}")
        return [*issues, issue]

    risk_checks = {
        "risk_score in [0, 1]": 0 <= risk_result.get("risk_score", -1) <= 1,
        "risk_level is valid": risk_result.get("risk_level") in {"low", "medium", "high"},
    }
    for check_name, passed in risk_checks.items():
        if passed:
            print(f"[OK] risk memory test: {check_name}")
        else:
            print(f"[FAILED] risk memory test: {check_name}")
            issues.append(f"risk memory test failed: {check_name}")

    return issues


def check_report_service_memory_test() -> list[str]:
    issues: list[str] = []
    risk_service, risk_issues = check_service_imports(
        "src.services.risk_service",
        REQUIRED_RISK_FUNCTIONS,
        "risk_service",
    )
    report_service, report_issues = check_service_imports(
        "src.services.report_service",
        REQUIRED_REPORT_SERVICE_FUNCTIONS,
        "report_service",
    )
    issues.extend(risk_issues)
    issues.extend(report_issues)
    if issues:
        return issues

    print("Running in-memory report_service test...")
    features = {
        "predicted_area_ratio": 0.037,
        "connected_component_count": 4,
        "max_component_area": 1240,
        "max_component_bbox_width": 83,
        "max_component_bbox_height": 12,
        "elongation_ratio": 6.91,
        "mask_height": 256,
        "mask_width": 512,
        "defect_pixel_count": 4850,
    }
    image_metadata = {
        "original_filename": "test_image.png",
        "width": 512,
        "height": 256,
    }

    try:
        risk_result = risk_service.calculate_risk(features)
        report = report_service.build_realtime_report(
            "INSPECT-TEST",
            image_metadata,
            features,
            risk_result,
        )
        markdown = report_service.build_realtime_markdown_report(report)
    except Exception as exc:  # noqa: BLE001
        issue = f"report_service memory test failed: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    report_checks = {
        "inspection_id matches": report.get("inspection_id") == "INSPECT-TEST",
        "material_interpretation present": bool(report.get("material_interpretation")),
        "process_risk_hint present": bool(report.get("process_risk_hint")),
        "reinspection_suggestion present": bool(report.get("reinspection_suggestion")),
        "boundary_statement present": bool(report.get("boundary_statement")),
        "markdown title present": "MaterialInspect AI 辅助质检报告" in markdown,
        "markdown boundary section present": "边界声明" in markdown,
        "markdown excludes mm": "mm" not in markdown,
        "markdown excludes μm": "μm" not in markdown,
    }
    for check_name, passed in report_checks.items():
        if passed:
            print(f"[OK] report_service memory test: {check_name}")
        else:
            print(f"[FAILED] report_service memory test: {check_name}")
            issues.append(f"report_service memory test failed: {check_name}")

    return issues


def check_realtime_inference_interfaces() -> list[str]:
    issues: list[str] = []
    _, segmentation_issues = check_service_imports(
        "src.services.segmentation_service",
        REQUIRED_SEGMENTATION_FUNCTIONS,
        "segmentation_service",
    )
    inference_service, inference_issues = check_service_imports(
        "src.services.inference_service",
        REQUIRED_INFERENCE_FUNCTIONS,
        "inference_service",
    )
    issues.extend(segmentation_issues)
    issues.extend(inference_issues)
    if issues:
        return issues

    print("Checking realtime dependency validation...")
    try:
        dependency_status = inference_service.validate_realtime_dependencies()
        segmentation_status = dependency_status.get("segmentation_status", {})
    except Exception as exc:  # noqa: BLE001
        issue = f"validate_realtime_dependencies failed: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    dependency_checks = {
        "returns dict": isinstance(dependency_status, dict),
        "ready_for_realtime present": "ready_for_realtime" in dependency_status,
        "message present": bool(dependency_status.get("message")),
        "segmentation status returns dict": isinstance(segmentation_status, dict),
        "segmentation available present": "available" in segmentation_status,
        "segmentation implementation_ready present": "implementation_ready" in segmentation_status,
        "segmentation reason present": bool(segmentation_status.get("reason")),
    }
    for check_name, passed in dependency_checks.items():
        if passed:
            print(f"[OK] realtime dependency validation: {check_name}")
        else:
            print(f"[FAILED] realtime dependency validation: {check_name}")
            issues.append(f"realtime dependency validation failed: {check_name}")

    return issues


def check_fastapi_platform() -> list[str]:
    """Run the current FastAPI contract and storage-boundary checks."""
    print("Checking FastAPI platform contract...")
    try:
        from scripts.platform_smoke_check import main as platform_smoke_main
    except Exception as exc:  # noqa: BLE001
        issue = f"platform smoke check cannot be imported: {exc}"
        print(f"[FAILED] {issue}")
        return [issue]

    if platform_smoke_main() != 0:
        issue = "FastAPI platform smoke check failed"
        print(f"[FAILED] {issue}")
        return [issue]
    return []


def main() -> int:
    missing_paths = check_required_paths()
    app_compile_issues = check_streamlit_app_compiles()
    app_ui_marker_issues = check_streamlit_product_ui_markers()
    auxiliary_script_issues = check_auxiliary_scripts_compile()
    report_issues = check_inspection_report()
    storage_issues = check_storage_service_imports()
    quantification_risk_issues = check_quantification_and_risk_memory_test()
    report_service_issues = check_report_service_memory_test()
    realtime_inference_issues = check_realtime_inference_interfaces()
    fastapi_platform_issues = check_fastapi_platform()
    issues = [
        *missing_paths,
        *app_compile_issues,
        *app_ui_marker_issues,
        *auxiliary_script_issues,
        *report_issues,
        *storage_issues,
        *quantification_risk_issues,
        *report_service_issues,
        *realtime_inference_issues,
        *fastapi_platform_issues,
    ]

    if issues:
        print("HEALTH CHECK FAILED")
        print("Missing or invalid items:")
        for issue in issues:
            print(f"- {issue}")
        return 1

    print("HEALTH CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
