"""Lightweight semantic checks for the V1 HTML report adapter and template."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.report.html_report import generate_report_html  # noqa: E402
from backend.app.schemas.inspection_result import InspectionResultV1, ModelRun, ModelRuns  # noqa: E402
from backend.app.services.report_adapter import build_report_view_model  # noqa: E402
from backend.app.services.result_normalizer import normalize_legacy_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def records() -> list[tuple[dict, dict]]:
    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT * FROM inference_records WHERE is_mock = 0 ORDER BY created_at DESC LIMIT 20"
    ).fetchall()
    connection.close()
    return [(json.loads(row["result_json"]), dict(row)) for row in rows]


def main() -> int:
    source_rows = records()
    with_defect = next((item for item in source_rows if item[0].get("defects")), None)
    without_defect = next((item for item in source_rows if not item[0].get("defects")), None)
    if with_defect is None:
        raise AssertionError("no real defect record available")

    raw, metadata = with_defect
    result = normalize_legacy_result(raw, metadata)
    view = build_report_view_model(result)
    html = generate_report_html(view)
    primary = result.defects[0]
    check(primary.class_name in html, "V1 report preserves the core defect class")
    check((result.risk.level or "暂无可靠数据") in html, "V1 report preserves the risk level")
    check(view.artifacts.original_image in html, "V1 report preserves public artifact URLs")
    check(f"图像级缺陷实例数：{len(result.defects)}" in html, "image defect count uses defect instances")
    check("框内连通区域数" in html, "component count has its own label")
    check("最大连通区域面积" in html and "总缺陷面积" not in html, "largest component is not labeled as total area")
    check("异常检测本次未运行" in html, "unexecuted PatchCore has no anomaly conclusion")
    check("异常检测热图" not in html, "unexecuted PatchCore has no anomaly heatmap")
    check("分割可视化" in html, "segmentation visualization has the correct label")
    check("本结果为启发式风险评估" in html, "provisional risk boundary is present")
    check("存在跨数据集泛化限制" in html, "cross-dataset segmentation limitation is present")
    check(not re.search(r"[A-Za-z]:[\\/]|/home/|/tmp/|/Users/", html), "report contains no absolute server path")
    check("mm²" not in html and "μm" not in html, "report contains no unsupported physical unit")

    unknown_raw = {**raw, "defects": [{**raw["defects"][0], "defect_class": "unknown_new_class"}]}
    unknown_view = build_report_view_model(normalize_legacy_result(unknown_raw, metadata))
    unknown_html = generate_report_html(unknown_view)
    check("当前缺陷类别不确定" in unknown_html, "unknown class uses neutral knowledge fallback")

    if without_defect is not None:
        empty_html = generate_report_html(build_report_view_model(normalize_legacy_result(*without_defect)))
    else:
        empty_html = generate_report_html(build_report_view_model(result.model_copy(update={"defects": []})))
    check("未发现已知缺陷实例" in empty_html, "no-defect record renders without pretending the model did not run")

    failed = InspectionResultV1(
        record_id="REC_FAILED_TEST",
        status="failed",
        model_runs=ModelRuns(detection=ModelRun(executed=True, model_name="Detector", status="failed")),
    )
    failed_html = generate_report_html(build_report_view_model(failed))
    check("运行失败" in failed_html, "failed model status renders explicitly")
    check("None" not in html and "None" not in empty_html and "None" not in failed_html, "empty fields never render as None")
    print("HTML REPORT V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
