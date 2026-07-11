"""Commercial Streamlit MVP for the metal defect inspection prototype."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import streamlit as st
from PIL import Image

from src.services.export_service import build_markdown_report
from src.services.inference_service import (
    check_model_availability,
    run_realtime_inspection,
    validate_realtime_dependencies,
)
from src.services.storage_service import load_history, sanitize_filename


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
UPLOAD_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff"]

GC10_PREDICTIONS_DIR = Path("results/gc10_yolo_baseline/predictions")
SEVERSTAL_REPORT_CSV = Path("results/severstal_segmentation_baseline/inspection_report.csv")
SEVERSTAL_PREDICTIONS_DIR = Path("results/severstal_segmentation_baseline/predictions")

GC10_METRICS = {
    "mAP@0.5": 0.6966,
    "mAP@0.5:0.95": 0.3530,
    "Precision": 0.6741,
    "Recall": 0.6608,
}

SEVERSTAL_METRICS = {
    "Dice": 0.565233,
    "IoU": 0.421589,
    "Pixel Precision": 0.665346,
    "Pixel Recall": 0.546807,
}

REPORT_FIELDS = [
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

NUMERIC_REPORT_FIELDS = [
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
    "risk_score",
]

RISK_ORDER = ["low", "medium", "high"]
RISK_CLASS = {"low": "risk-low", "medium": "risk-medium", "high": "risk-high"}
RISK_REASON_ZH = {
    "elongated defect morphology": "细长缺陷形貌",
    "many connected components": "多连通域缺陷",
    "high predicted area ratio": "较高缺陷面积占比",
    "large maximum component": "大尺寸主缺陷区域",
    "low predicted defect burden": "低预测缺陷负担",
}
SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def configure_page() -> None:
    st.set_page_config(
        page_title="MaterialInspect AI",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .app-subtitle {
            color: #334155;
            font-size: 1.08rem;
            font-weight: 600;
            margin-top: -0.45rem;
            margin-bottom: 0.45rem;
        }
        .product-position {
            color: #475569;
            font-size: 0.98rem;
            margin-bottom: 0.35rem;
        }
        .boundary-strip {
            background: #f8fafc;
            border-left: 4px solid #64748b;
            border-radius: 8px;
            color: #334155;
            margin: 0.7rem 0 1rem 0;
            padding: 0.75rem 0.9rem;
        }
        .section-note {
            color: #64748b;
            font-size: 0.95rem;
        }
        .section-title {
            color: #0f172a;
            font-size: 1.08rem;
            font-weight: 700;
            margin: 0.8rem 0 0.35rem 0;
        }
        .risk-pill {
            border-radius: 999px;
            display: inline-block;
            font-weight: 700;
            letter-spacing: 0.02em;
            padding: 0.2rem 0.7rem;
            text-transform: uppercase;
        }
        .risk-low {
            background: #dcfce7;
            color: #166534;
        }
        .risk-medium {
            background: #fef3c7;
            color: #92400e;
        }
        .risk-high {
            background: #fee2e2;
            color: #991b1b;
        }
        .soft-panel {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1rem;
        }
        .flow-card {
            background: #f8fafc;
            border: 1px solid #dbe3ef;
            border-radius: 8px;
            min-height: 92px;
            padding: 0.9rem;
        }
        .flow-card-title {
            color: #0f172a;
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .flow-card-body {
            color: #475569;
            font-size: 0.86rem;
            line-height: 1.45;
        }
        .summary-card {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .summary-title {
            color: #0f172a;
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .boundary-box {
            background: #fff7ed;
            border: 1px solid #fed7aa;
            border-radius: 8px;
            color: #7c2d12;
            padding: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.title("MaterialInspect AI")
    st.markdown(
        "<div class='app-subtitle'>金属表面缺陷智能检测、量化表征与风险评估平台</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='product-position'>上传金属表面图像后，系统可完成真实 U-Net 缺陷分割、几何量化、"
        "启发式风险排序和辅助质检报告生成。</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='boundary-strip'>本系统用于辅助质检和复检优先级排序，不作为企业最终接收或拒收依据。</div>",
        unsafe_allow_html=True,
    )


def list_image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def show_image(path: Path, caption: str, use_container_width: bool = True) -> None:
    try:
        image = Image.open(path)
    except FileNotFoundError:
        st.info(f"未找到图片：{path.as_posix()}")
        return
    except OSError as exc:
        st.warning(f"无法读取图片 {path.as_posix()}：{exc}")
        return
    st.image(image, caption=caption, use_container_width=use_container_width)


@st.cache_data(show_spinner=False)
def load_inspection_report(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def read_report() -> tuple[pd.DataFrame | None, str | None]:
    if not SEVERSTAL_REPORT_CSV.exists():
        return None, (
            "未找到 inspection_report.csv。请先运行："
            "python src/report/generate_severstal_report.py"
        )
    try:
        report_df = load_inspection_report(SEVERSTAL_REPORT_CSV.as_posix())
    except Exception as exc:  # noqa: BLE001
        return None, f"无法读取 inspection_report.csv：{exc}"

    missing_fields = [field for field in ["image_id", *REPORT_FIELDS] if field not in report_df.columns]
    if missing_fields:
        return None, "inspection_report.csv 缺少字段：" + "，".join(missing_fields)
    return report_df, None


def severstal_sample_paths(image_id: str) -> dict[str, Path]:
    return {
        "原图": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_original.jpg",
        "真实 mask": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_true_mask.png",
        "预测 mask": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_pred_mask.png",
        "overlay": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_overlay.jpg",
    }


def collect_severstal_sample_ids(report_df: pd.DataFrame | None) -> list[str]:
    if report_df is not None and not report_df.empty and "image_id" in report_df.columns:
        return sorted(report_df["image_id"].astype(str).unique().tolist())
    if not SEVERSTAL_PREDICTIONS_DIR.exists():
        return []

    suffixes = ["_original", "_true_mask", "_pred_mask", "_overlay"]
    sample_ids: set[str] = set()
    for path in list_image_files(SEVERSTAL_PREDICTIONS_DIR):
        stem = path.stem
        for suffix in suffixes:
            if stem.endswith(suffix):
                sample_ids.add(stem[: -len(suffix)])
                break
    return sorted(sample_ids)


def render_risk_label(risk_level: str) -> None:
    normalized = str(risk_level).strip().lower()
    css_class = RISK_CLASS.get(normalized, "risk-low")
    label = normalized if normalized in RISK_ORDER else "unknown"
    st.markdown(
        f"<span class='risk-pill {css_class}'>{label}</span>",
        unsafe_allow_html=True,
    )


def render_metric_row(metrics: dict[str, float], precision: int = 4) -> None:
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics.items()):
        with column:
            st.metric(label, f"{value:.{precision}f}")


def render_metric_card(column, label: str, value: str | int, help_text: str | None = None) -> None:
    with column:
        with st.container(border=True):
            st.metric(label, value)
            if help_text:
                st.caption(help_text)


def render_flow_cards(items: list[tuple[str, str]], columns_per_row: int = 6) -> None:
    for start in range(0, len(items), columns_per_row):
        columns = st.columns(min(columns_per_row, len(items) - start))
        for column, (title, body) in zip(columns, items[start : start + columns_per_row]):
            with column:
                st.markdown(
                    f"""
                    <div class="flow-card">
                        <div class="flow-card-title">{title}</div>
                        <div class="flow-card-body">{body}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def reinspection_priority_text(risk_level: str) -> str:
    normalized = str(risk_level).strip().lower()
    if normalized == "high":
        return "建议优先安排人工复检，并结合显微观察或工艺记录进一步确认。"
    if normalized == "medium":
        return "建议在后续质检流程中优先关注，必要时尽快完成复检。"
    return "建议按常规流程复核，通常无需加急处理。"


def format_risk_reason_zh(risk_reason: str) -> str:
    reasons = [reason.strip() for reason in str(risk_reason).split(";") if reason.strip()]
    translated = [RISK_REASON_ZH.get(reason, reason) for reason in reasons]
    return "；".join(translated) if translated else "暂无明确风险来源"


def render_severstal_images(image_id: str) -> None:
    paths = severstal_sample_paths(image_id)
    available = {name: path for name, path in paths.items() if path.exists()}
    missing = [name for name, path in paths.items() if not path.exists()]

    if not available:
        st.warning(f"未找到 image_id={image_id} 的预测图片。")
        return
    if missing:
        st.info("部分图片缺失：" + "，".join(missing))

    first_row = st.columns(2)
    second_row = st.columns(2)
    layout = [
        (first_row[0], "原图"),
        (first_row[1], "真实 mask"),
        (second_row[0], "预测 mask"),
        (second_row[1], "overlay"),
    ]
    for column, title in layout:
        with column:
            path = paths[title]
            if path.exists():
                show_image(path, caption=title)
            else:
                st.info(f"{title} 暂不可用")


def normalize_history_records(records: list[dict]) -> pd.DataFrame:
    fields = [
        "created_at",
        "inspection_id",
        "original_filename",
        "risk_level",
        "risk_score",
        "predicted_area_ratio",
        "connected_component_count",
        "image_path",
        "pred_mask_path",
        "overlay_path",
        "report_path",
    ]
    rows = [{field: record.get(field) for field in fields} for record in records]
    history_df = pd.DataFrame(rows, columns=fields)
    if not history_df.empty:
        history_df = history_df.iloc[::-1].reset_index(drop=True)
    return history_df


def load_realtime_history_df(limit: int | None = None) -> pd.DataFrame:
    return normalize_history_records(load_history(limit=limit))


def render_realtime_dashboard_summary() -> None:
    st.subheader("实时分析工作台")
    history_df = load_realtime_history_df()
    if history_df.empty:
        st.info("暂无实时分析记录，请先进入 Upload & Analyze 或 Batch Analyze 完成一次实时分析。")
        return

    risk_levels = history_df["risk_level"].fillna("").astype(str).str.lower()
    area_ratio = pd.to_numeric(history_df["predicted_area_ratio"], errors="coerce")
    average_area_ratio = area_ratio.dropna().mean()
    average_area_text = "暂无" if pd.isna(average_area_ratio) else f"{average_area_ratio * 100:.2f}%"
    latest_time = history_df["created_at"].iloc[0] if "created_at" in history_df else "暂无"

    summary_columns = st.columns(5)
    summary_columns[0].metric("实时分析总数", len(history_df))
    summary_columns[1].metric("高风险样品数", int((risk_levels == "high").sum()))
    summary_columns[2].metric("中风险样品数", int((risk_levels == "medium").sum()))
    summary_columns[3].metric("平均缺陷面积占比", average_area_text)
    summary_columns[4].metric("最近一次分析时间", str(latest_time or "暂无"))

    st.markdown("**实时风险分布**")
    risk_counts = {risk: int((risk_levels == risk).sum()) for risk in RISK_ORDER}
    risk_columns = st.columns(3)
    for column, risk in zip(risk_columns, RISK_ORDER):
        with column:
            st.metric(risk, risk_counts[risk])
    st.bar_chart(pd.DataFrame({"count": risk_counts}).T)

    st.markdown("**最近实时分析任务**")
    render_realtime_history_table(history_df.head(10))


def render_realtime_history_table(history_df: pd.DataFrame) -> None:
    if history_df.empty:
        st.info("暂无实时分析记录，请先进入 Upload & Analyze 或 Batch Analyze 完成一次实时分析。")
        return

    display_fields = [
        "created_at",
        "inspection_id",
        "original_filename",
        "risk_level",
        "risk_score",
        "predicted_area_ratio",
        "connected_component_count",
        "report_path",
    ]
    safe_df = history_df.copy()
    for field in display_fields:
        if field not in safe_df.columns:
            safe_df[field] = None
    st.dataframe(safe_df[display_fields], use_container_width=True)


def render_dashboard(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Dashboard")
    st.markdown(
        "<div class='section-note'>面向金属表面质检任务的实时分析工作台。</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-title'>系统能力闭环</div>", unsafe_allow_html=True)
    render_flow_cards(
        [
            ("图像输入", "上传单张或批量金属表面图像。"),
            ("U-Net 分割", "使用真实 Severstal U-Net 输出 pred_mask。"),
            ("几何量化", "基于 mask 提取面积、连通域和延展性。"),
            ("风险评分", "启发式计算复检优先级。"),
            ("材料解释", "以谨慎措辞生成质检辅助说明。"),
            ("报告归档", "保存 Markdown 报告和 runtime history。"),
        ]
    )

    st.divider()
    render_realtime_dashboard_summary()

    st.divider()
    st.subheader("模型能力概览")
    overview_columns = st.columns(4)
    render_metric_card(overview_columns[0], "GC10 mAP@0.5", f"{GC10_METRICS['mAP@0.5']:.4f}", "YOLOv8n 缺陷检测基线")
    render_metric_card(overview_columns[1], "Severstal Dice", f"{SEVERSTAL_METRICS['Dice']:.6f}", "U-Net 二分类分割")
    render_metric_card(overview_columns[2], "Severstal IoU", f"{SEVERSTAL_METRICS['IoU']:.6f}", "预测 mask 与标注重叠指标")
    render_metric_card(overview_columns[3], "当前推理模型", "Severstal U-Net", "实时分割入口")

    st.divider()
    st.subheader("离线样例资产")
    gc10_images = list_image_files(GC10_PREDICTIONS_DIR)
    severstal_images = list_image_files(SEVERSTAL_PREDICTIONS_DIR)
    report_count = 0 if report_df is None else len(report_df)
    asset_columns = st.columns(3)
    render_metric_card(asset_columns[0], "GC10 样例图", len(gc10_images), "用于检测样例展示")
    render_metric_card(asset_columns[1], "Severstal 图像文件", len(severstal_images), "原图、mask、overlay")
    render_metric_card(asset_columns[2], "离线报告样例", report_count, "inspection_report.csv")

    st.divider()
    st.subheader("离线报告风险分布")
    if report_error:
        st.warning(report_error)
        return
    if report_df is None or report_df.empty:
        st.info("暂无报告样例可统计。")
        return

    risk_counts = report_df["risk_level"].astype(str).str.lower().value_counts()
    risk_columns = st.columns(3)
    for column, risk in zip(risk_columns, RISK_ORDER):
        count = int(risk_counts.get(risk, 0))
        ratio = count / len(report_df) if len(report_df) else 0
        with column:
            st.metric(risk, f"{count}", f"{ratio:.0%}")

    with st.expander("风险评分说明", expanded=False):
        st.write("当前风险评分为启发式辅助排序，基于预测 mask 的面积、连通域数量、延展性和最大连通域面积。")
        st.write("该排序用于复检优先级提示，不作为企业最终接收或拒收依据。")


def render_model_status(status: dict[str, bool | str]) -> None:
    st.subheader("模型状态检查")

    status_columns = st.columns(2)
    with status_columns[0]:
        st.metric("GC10 检测权重", "已检测到" if status["gc10_detector_available"] else "未检测到")
        st.caption(str(status["gc10_detector_path"]))
    with status_columns[1]:
        st.metric("Severstal 分割权重", "已检测到" if status["severstal_segmenter_available"] else "未检测到")
        st.caption(str(status["severstal_segmenter_path"]))

    if status["ready_for_full_pipeline"]:
        st.success(str(status["message"]))
    elif status["gc10_detector_available"] or status["severstal_segmenter_available"]:
        st.info(str(status["message"]))
    else:
        st.warning(str(status["message"]))


def render_realtime_dependency_status() -> None:
    st.subheader("实时分析依赖状态")
    dependency_status = validate_realtime_dependencies()
    segmentation_status = dependency_status.get("segmentation_status", {})

    status_columns = st.columns(4)
    status_columns[0].metric("存储目录", "就绪" if dependency_status.get("storage_ready") else "未就绪")
    status_columns[1].metric("量化服务", "就绪" if dependency_status.get("quantification_ready") else "未就绪")
    status_columns[2].metric("风险服务", "就绪" if dependency_status.get("risk_ready") else "未就绪")
    status_columns[3].metric("报告服务", "就绪" if dependency_status.get("report_ready") else "未就绪")

    if dependency_status.get("ready_for_realtime"):
        st.success(str(dependency_status.get("message", "实时分析依赖已就绪。")))
    else:
        st.warning(str(dependency_status.get("message", "实时分析依赖尚未全部就绪。")))

    if isinstance(segmentation_status, dict):
        st.caption("分割适配器状态：" + str(segmentation_status.get("reason", "暂无状态说明")))


def render_uploaded_image_preview(uploaded_file) -> Image.Image | None:
    if uploaded_file is None:
        st.info("请上传一张金属表面图片，然后点击开始实时分析。")
        return None

    try:
        image = Image.open(uploaded_file)
        image.load()
    except OSError as exc:
        st.warning(f"无法读取上传图片：{exc}")
        return None

    width, height = image.size
    image_format = image.format or uploaded_file.type or "unknown"

    st.subheader("上传图像信息")
    info_columns = st.columns(3)
    info_columns[0].metric("文件名", uploaded_file.name)
    info_columns[1].metric("图像尺寸", f"{width} x {height}")
    info_columns[2].metric("图像格式", image_format)

    st.image(image, caption="上传原图预览", use_container_width=True)
    return image


def render_realtime_unavailable_result(result: dict) -> None:
    st.subheader("实时分析不可用")
    st.warning(str(result.get("message", "当前不能生成实时分析结果。")))
    st.metric("检测编号", str(result.get("inspection_id", "N/A")))
    st.code(str(result.get("status", "unknown")), language="text")

    artifacts = result.get("artifacts") or {}
    uploaded_image = artifacts.get("uploaded_image")
    if uploaded_image:
        st.caption("上传原图保存路径")
        st.code(str(uploaded_image), language="text")

    model_status = result.get("model_status") or result.get("segmentation_status") or {}
    if isinstance(model_status, dict):
        reason = model_status.get("reason")
        if reason:
            st.info(str(reason))
    segmentation_result = result.get("segmentation_result") or {}
    if isinstance(segmentation_result, dict) and segmentation_result.get("message"):
        st.caption("分割流程返回信息：" + str(segmentation_result.get("message")))

    st.error("当前未生成预测 mask、overlay、风险等级或报告，因为实时分割模型不可用或推理失败。")
    st.write("可以继续查看 Sample Gallery 和 Inspection Report 中的离线样例，了解完整展示链路。")


def safe_open_image(path) -> Image.Image | None:
    try:
        return Image.open(Path(str(path)))
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        st.warning(f"无法读取图片：{path}；原因：{exc}")
        return None


def safe_read_text(path) -> str | None:
    try:
        return Path(str(path)).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        st.warning(f"无法读取报告文件：{path}；原因：{exc}")
        return None


def render_artifact_image(path_or_image, caption: str) -> None:
    if path_or_image is None:
        st.info(f"{caption} 暂不可用")
        return

    if isinstance(path_or_image, Image.Image):
        st.image(path_or_image, caption=caption, use_container_width=True)
        return

    image_path = Path(str(path_or_image))
    if image_path.exists():
        image = safe_open_image(image_path)
        if image is not None:
            st.image(image, caption=caption, use_container_width=True)
    else:
        st.warning(f"{caption} 文件暂不可用：{image_path.as_posix()}")


def format_optional_float(value, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def format_dimension_pair(width, height) -> str:
    if width in (None, "") or height in (None, ""):
        return "N/A"
    return f"{width} x {height}"


def render_realtime_status_panel(result: dict) -> None:
    inspection_id = str(result.get("inspection_id", "N/A"))
    segmentation_result = result.get("segmentation_result") or {}
    st.subheader("实时分析结果")
    st.success("实时分析完成。")
    status_columns = st.columns(4)
    status_columns[0].metric("检测编号", inspection_id)
    status_columns[1].metric("状态", str(result.get("status", "N/A")))
    status_columns[2].metric("模型", str(segmentation_result.get("model_name", "N/A")))
    status_columns[3].metric("设备", str(segmentation_result.get("device", "N/A")))

    detail_columns = st.columns(2)
    detail_columns[0].metric("输入尺寸", str(segmentation_result.get("input_size", "N/A")))
    detail_columns[1].metric("阈值", str(segmentation_result.get("threshold", "N/A")))


def render_realtime_dimension_flow_panel(result: dict) -> None:
    image_metadata = result.get("image_metadata") or {}
    segmentation_result = result.get("segmentation_result") or {}
    features = result.get("features") or {}

    original_width = segmentation_result.get("original_width", image_metadata.get("width"))
    original_height = segmentation_result.get("original_height", image_metadata.get("height"))
    saved_width = image_metadata.get("width")
    saved_height = image_metadata.get("height")
    model_input_width = segmentation_result.get("model_input_width", 512)
    model_input_height = segmentation_result.get("model_input_height", 256)
    mask_width = segmentation_result.get("mask_width", features.get("mask_width"))
    mask_height = segmentation_result.get("mask_height", features.get("mask_height"))
    overlay_width = segmentation_result.get("overlay_width")
    overlay_height = segmentation_result.get("overlay_height")

    st.subheader("图像尺寸链路")
    with st.expander("查看图像尺寸详情", expanded=True):
        dimension_columns = st.columns(3)
        dimension_columns[0].metric("上传原图尺寸", format_dimension_pair(original_width, original_height))
        dimension_columns[1].metric("保存原图尺寸", format_dimension_pair(saved_width, saved_height))
        dimension_columns[2].metric("模型输入尺寸", format_dimension_pair(model_input_width, model_input_height))

        result_columns = st.columns(2)
        result_columns[0].metric("pred_mask 尺寸", format_dimension_pair(mask_width, mask_height))
        result_columns[1].metric("overlay 尺寸", format_dimension_pair(overlay_width, overlay_height))

        st.info(
            "模型推理会将图像 resize 到 512×256，这是 Severstal U-Net 的输入尺度；"
            "原图保存和 overlay 展示应保留上传图像原始尺寸。几何量来自 512×256 的预测 mask，"
            "因此当前为像素尺度结果。"
        )


def render_realtime_image_panel(result: dict) -> None:
    st.subheader("图像结果")

    artifacts = result.get("artifacts") or {}
    uploaded_image_path = artifacts.get("uploaded_image")
    if uploaded_image_path:
        st.caption("上传原图保存路径")
        st.code(str(uploaded_image_path), language="text")

    image_columns = st.columns(2)
    with image_columns[0]:
        render_artifact_image(uploaded_image_path, "原始尺寸图")
    with image_columns[1]:
        render_artifact_image(artifacts.get("overlay"), "基于原图尺寸的缺陷叠加图")

    st.caption("pred_mask 是 512×256 的模型输出 mask，用于像素尺度量化；它不是上传原图被裁剪后的显示。")
    render_artifact_image(artifacts.get("pred_mask"), "真实 U-Net 预测 mask（512×256 模型输出）")


def render_realtime_quantification_panel(result: dict) -> None:
    features = result.get("features") or {}
    st.subheader("量化指标")
    area_ratio = features.get("predicted_area_ratio")
    try:
        area_ratio_float = float(area_ratio)
        area_ratio_text = f"{area_ratio_float * 100:.2f}% ({area_ratio_float:.6f})"
    except (TypeError, ValueError):
        area_ratio_text = "N/A"

    metric_columns = st.columns(4)
    metric_columns[0].metric("缺陷面积占比", area_ratio_text)
    metric_columns[1].metric("缺陷像素数", f"{features.get('defect_pixel_count', 'N/A')} pixel")
    metric_columns[2].metric("连通域数量", str(features.get("connected_component_count", "N/A")))
    metric_columns[3].metric("最大连通域面积", f"{features.get('max_component_area', 'N/A')} px²")

    more_columns = st.columns(3)
    more_columns[0].metric("最大框宽度", f"{features.get('max_component_bbox_width', 'N/A')} pixel")
    more_columns[1].metric("最大框高度", f"{features.get('max_component_bbox_height', 'N/A')} pixel")
    more_columns[2].metric("延展性指标", format_optional_float(features.get("elongation_ratio")))

    mask_width = features.get("mask_width", "N/A")
    mask_height = features.get("mask_height", "N/A")
    st.caption(f"mask 尺寸：{mask_width} x {mask_height} pixel。当前几何量为像素尺度结果。")


def render_realtime_risk_panel(result: dict) -> None:
    risk_result = result.get("risk_result") or {}
    report = result.get("report") or {}
    st.subheader("风险评估")
    risk_level = str(risk_result.get("risk_level", "N/A"))
    risk_columns = st.columns([1, 1, 2])
    risk_columns[0].metric("风险分数", format_optional_float(risk_result.get("risk_score")))
    with risk_columns[1]:
        st.write("风险等级")
        render_risk_label(risk_level)
        st.caption(str(report.get("risk_level_zh", risk_level)))
    with risk_columns[2]:
        st.write("主要风险来源")
        st.write(str(report.get("risk_reason_zh", risk_result.get("risk_reason", "N/A"))))
        st.caption(str(risk_result.get("risk_reason", "")))

    with st.expander("风险因子", expanded=False):
        st.json(risk_result.get("risk_factors", {}))
    st.info("风险评分是启发式复检优先级排序，不是工业判废标准，也不是材料失效概率。")


def render_realtime_report_panel(result: dict, key_suffix: str = "") -> None:
    inspection_id = str(result.get("inspection_id", "unknown"))
    report = result.get("report") or {}
    st.subheader("报告解释与下载")
    st.markdown("**材料学解释**")
    st.write(report.get("material_interpretation", "暂无材料解释。"))
    st.markdown("**工艺风险提示**")
    st.write(report.get("process_risk_hint", "暂无工艺风险提示。"))
    st.markdown("**复检建议**")
    st.write(report.get("reinspection_suggestion", "暂无复检建议。"))
    st.markdown("**边界声明**")
    st.warning(report.get("boundary_statement", "暂无边界声明。"))

    markdown_report = result.get("markdown_report")
    if markdown_report:
        st.download_button(
            "下载实时分析 Markdown 报告",
            data=markdown_report,
            file_name=f"materialinspect_realtime_report_{inspection_id}.md",
            mime="text/markdown",
            key=f"download_realtime_report_{inspection_id}{key_suffix}",
        )
    else:
        st.info("当前没有可下载报告。")


def render_realtime_success_result(result: dict, key_suffix: str = "") -> None:
    render_realtime_status_panel(result)
    render_realtime_dimension_flow_panel(result)
    render_realtime_image_panel(result)
    render_realtime_quantification_panel(result)
    render_realtime_risk_panel(result)
    render_realtime_report_panel(result, key_suffix=key_suffix)


def render_analysis_result(result: dict | None) -> None:
    if result is None:
        return
    if result.get("success"):
        render_realtime_success_result(result)
    else:
        render_realtime_unavailable_result(result)


def render_realtime_history_panel() -> None:
    st.subheader("最近实时分析记录")
    render_realtime_history_table(load_realtime_history_df(limit=5))


def render_upload_analyze() -> None:
    st.header("Upload & Analyze")
    st.write(
        "适用于单张金属表面图像的快速检测与报告生成。点击分析后，系统会调用真实实时分析入口，"
        "完成 U-Net 分割、几何量化、风险排序和 Markdown 报告生成。"
    )

    st.markdown("<div class='section-title'>实时依赖状态</div>", unsafe_allow_html=True)
    status = check_model_availability()
    render_model_status(status)
    render_realtime_dependency_status()

    st.divider()
    st.markdown("<div class='section-title'>上传区</div>", unsafe_allow_html=True)
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "上传金属表面图片",
            type=UPLOAD_TYPES,
            accept_multiple_files=False,
            key="upload_analyze_file",
        )

    preview_col, status_col = st.columns([1.25, 1])
    with preview_col:
        image = render_uploaded_image_preview(uploaded_file)
    with status_col:
        with st.container(border=True):
            st.subheader("分析参数")
            sample_id = st.text_input("样品编号 sample_id（可选）", key="upload_sample_id")
            batch_id = st.text_input("批次号 batch_id（可选，仅用于前端展示）", key="upload_batch_id")
            if batch_id:
                st.caption(f"当前批次号：{batch_id}")

            st.subheader("分析状态")
            if image is None:
                st.write("请上传一张金属表面图片，然后点击开始实时分析。")
            else:
                st.write("图像已上传，尚未开始分析。")
                if st.button("开始实时分析", type="primary", key="start_realtime_analysis"):
                    with st.spinner("正在调用实时分析入口..."):
                        result = run_realtime_inspection(
                            image,
                            original_filename=uploaded_file.name,
                            sample_id=sample_id.strip() or None,
                        )
                    st.session_state["last_realtime_analysis_result"] = result
                    st.session_state["last_realtime_upload_name"] = uploaded_file.name
                    st.session_state["last_realtime_batch_id"] = batch_id

    st.markdown(
        """
        <div class="boundary-box">
        当前上传入口已接入实时分析服务。若分割模型 adapter 返回 unavailable 或 not_implemented，
        页面只展示不可用原因；不会对上传图片生成未经真实模型验证的预测 mask、风险等级、材料解释或报告。
        </div>
        """,
        unsafe_allow_html=True,
    )

    if image is not None:
        last_result = st.session_state.get("last_realtime_analysis_result")
        last_upload_name = st.session_state.get("last_realtime_upload_name")
        if last_result is not None and last_upload_name == uploaded_file.name:
            st.divider()
            st.markdown("<div class='section-title'>实时分析结果</div>", unsafe_allow_html=True)
            render_analysis_result(last_result)

    st.divider()
    render_realtime_history_panel()


def build_batch_sample_id(sample_prefix: str, batch_id: str, index: int) -> str:
    prefix = sanitize_filename(sample_prefix.strip() or "BATCH").upper()
    safe_batch_id = sanitize_filename(batch_id.strip()) if batch_id.strip() else ""
    parts = [prefix]
    if safe_batch_id:
        parts.append(safe_batch_id)
    parts.append(f"{index:03d}")
    return sanitize_filename("-".join(parts))


def build_batch_failure_result(
    inspection_id: str,
    original_filename: str,
    status: str,
    message: str,
    index: int,
) -> dict:
    return {
        "success": False,
        "status": status,
        "inspection_id": inspection_id,
        "original_filename": original_filename,
        "batch_index": index,
        "message": message,
        "artifacts": {
            "uploaded_image": None,
            "pred_mask": None,
            "overlay": None,
            "report": None,
        },
        "features": None,
        "risk_result": None,
        "report": None,
        "markdown_report": None,
    }


def batch_result_to_row(index: int, result: dict) -> dict:
    success = bool(result.get("success"))
    features = result.get("features") if isinstance(result.get("features"), dict) else {}
    risk_result = result.get("risk_result") if isinstance(result.get("risk_result"), dict) else {}
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}

    return {
        "index": index,
        "original_filename": result.get("original_filename")
        or (result.get("image_metadata") or {}).get("original_filename"),
        "inspection_id": result.get("inspection_id"),
        "success": success,
        "status": result.get("status"),
        "risk_level": risk_result.get("risk_level") if success else None,
        "risk_score": risk_result.get("risk_score") if success else None,
        "predicted_area_ratio": features.get("predicted_area_ratio") if success else None,
        "connected_component_count": features.get("connected_component_count") if success else None,
        "max_component_area": features.get("max_component_area") if success else None,
        "elongation_ratio": features.get("elongation_ratio") if success else None,
        "report_path": artifacts.get("report") if success else None,
        "message": result.get("message"),
    }


def build_batch_results_df(results: list[dict]) -> pd.DataFrame:
    rows = [batch_result_to_row(index, result) for index, result in enumerate(results, start=1)]
    return pd.DataFrame(
        rows,
        columns=[
            "index",
            "original_filename",
            "inspection_id",
            "success",
            "status",
            "risk_level",
            "risk_score",
            "predicted_area_ratio",
            "connected_component_count",
            "max_component_area",
            "elongation_ratio",
            "report_path",
            "message",
        ],
    )


def render_batch_summary(results: list[dict]) -> None:
    results_df = build_batch_results_df(results)
    if results_df.empty:
        return

    success_df = results_df[results_df["success"] == True].copy()  # noqa: E712
    risk_levels = success_df["risk_level"].fillna("").astype(str).str.lower() if not success_df.empty else pd.Series(dtype=str)
    area_ratio = pd.to_numeric(success_df.get("predicted_area_ratio"), errors="coerce") if not success_df.empty else pd.Series(dtype=float)
    risk_scores = pd.to_numeric(success_df.get("risk_score"), errors="coerce") if not success_df.empty else pd.Series(dtype=float)

    average_area = area_ratio.dropna().mean()
    average_risk = risk_scores.dropna().mean()
    average_area_text = "暂无" if pd.isna(average_area) else f"{average_area * 100:.2f}%"
    average_risk_text = "暂无" if pd.isna(average_risk) else f"{average_risk:.4f}"

    st.subheader("批量统计摘要")
    summary_columns = st.columns(4)
    summary_columns[0].metric("本批次总数", len(results_df))
    summary_columns[1].metric("成功分析数量", len(success_df))
    summary_columns[2].metric("失败数量", int((results_df["success"] != True).sum()))  # noqa: E712
    summary_columns[3].metric("平均缺陷面积占比", average_area_text)

    risk_columns = st.columns(4)
    risk_columns[0].metric("高风险数量", int((risk_levels == "high").sum()))
    risk_columns[1].metric("中风险数量", int((risk_levels == "medium").sum()))
    risk_columns[2].metric("低风险数量", int((risk_levels == "low").sum()))
    risk_columns[3].metric("平均风险分数", average_risk_text)


def render_batch_reinspection_hint(results: list[dict]) -> None:
    results_df = build_batch_results_df(results)
    if results_df.empty:
        return

    success_df = results_df[results_df["success"] == True].copy()  # noqa: E712
    if success_df.empty:
        st.info("当前批次没有成功样品，无法形成复检优先级提示。")
        return

    risk_levels = success_df["risk_level"].fillna("").astype(str).str.lower()
    high_count = int((risk_levels == "high").sum())
    medium_count = int((risk_levels == "medium").sum())
    low_count = int((risk_levels == "low").sum())

    st.markdown("<div class='section-title'>批量复检优先级提示</div>", unsafe_allow_html=True)
    hint_columns = st.columns(3)
    with hint_columns[0]:
        with st.container(border=True):
            st.markdown("**high 样品**")
            st.metric("优先复检", high_count)
            st.caption("建议优先安排人工复检和现场确认。")
    with hint_columns[1]:
        with st.container(border=True):
            st.markdown("**medium 样品**")
            st.metric("重点关注", medium_count)
            st.caption("建议在后续质检流程中重点关注。")
    with hint_columns[2]:
        with st.container(border=True):
            st.markdown("**low 样品**")
            st.metric("常规复核", low_count)
            st.caption("建议按常规质检流程复核。")


def render_batch_results_table(results: list[dict]) -> pd.DataFrame:
    results_df = build_batch_results_df(results)
    st.subheader("批量结果汇总")
    if results_df.empty:
        st.info("暂无批量分析结果。")
        return results_df

    st.dataframe(results_df, use_container_width=True)
    return results_df


def render_batch_detail(results: list[dict]) -> None:
    if not results:
        return

    options = list(range(len(results)))
    selected_index = st.selectbox(
        "选择批量样品查看详情",
        options,
        format_func=lambda idx: (
            f"{idx + 1}. "
            f"{results[idx].get('inspection_id') or results[idx].get('original_filename') or 'unknown'}"
        ),
        key="batch_result_detail_select",
    )
    selected_result = results[selected_index]

    st.subheader("批量样品详情")
    if selected_result.get("success"):
        render_realtime_success_result(selected_result, key_suffix=f"_batch_{selected_index}")
    else:
        render_realtime_unavailable_result(selected_result)


def render_batch_analyze() -> None:
    st.header("Batch Analyze / 批量实时分析")
    st.write(
        "适用于多张金属表面图像的批量质检初筛。系统会逐张执行真实 U-Net 分割、自动量化、"
        "启发式风险排序和报告归档。"
    )
    render_flow_cards(
        [
            ("多图上传", "选择一组待检金属表面图片。"),
            ("逐张真实分割", "每张图片调用实时 U-Net 推理入口。"),
            ("自动量化", "从真实 pred_mask 提取像素尺度几何量。"),
            ("风险排序", "使用既有启发式公式排序复检优先级。"),
            ("报告归档", "写入 runtime history 并保存 Markdown 报告。"),
        ],
        columns_per_row=5,
    )
    st.warning("失败样品只显示失败原因，不会补造预测 mask、风险等级、材料解释或报告。")

    st.markdown("<div class='section-title'>上传区</div>", unsafe_allow_html=True)
    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "上传多张金属表面图片",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
            key="batch_upload_files",
        )
    uploaded_files = uploaded_files or []

    st.markdown("<div class='section-title'>批次参数</div>", unsafe_allow_html=True)
    with st.container(border=True):
        config_columns = st.columns(2)
        with config_columns[0]:
            batch_id = st.text_input("批次号 batch_id（可选）", key="batch_analyze_batch_id")
        with config_columns[1]:
            sample_prefix = st.text_input("样品编号前缀 sample_prefix（可选）", value="BATCH", key="batch_analyze_sample_prefix")

    if len(uploaded_files) > 20:
        st.warning("批量推理可能耗时较长。")

    if uploaded_files:
        st.info(f"已选择 {len(uploaded_files)} 张图片，尚未开始批量分析。")
    else:
        st.info("请上传多张金属表面图片，然后点击开始批量实时分析。")

    action_columns = st.columns([1, 1, 4])
    start_clicked = action_columns[0].button(
        "开始批量实时分析",
        type="primary",
        key="start_batch_realtime_analysis",
    )
    clear_clicked = action_columns[1].button("清除本页批量结果", key="clear_batch_results")
    if clear_clicked:
        st.session_state.pop("batch_analysis_results", None)
        st.session_state.pop("batch_analysis_batch_id", None)
        st.session_state.pop("batch_analysis_file_count", None)
        st.info("已清除本页批量结果。runtime 文件未删除。")

    if start_clicked:
        if not uploaded_files:
            st.warning("请先上传至少一张图片。")
        else:
            progress_bar = st.progress(0)
            status_placeholder = st.empty()
            batch_results: list[dict] = []
            total_files = len(uploaded_files)

            for index, uploaded_file in enumerate(uploaded_files, start=1):
                sample_id = build_batch_sample_id(sample_prefix, batch_id, index)
                status_placeholder.info(f"正在分析 {index}/{total_files}：{uploaded_file.name}")
                try:
                    uploaded_file.seek(0)
                    image = Image.open(uploaded_file)
                    image.load()
                    result = run_realtime_inspection(
                        image,
                        original_filename=uploaded_file.name,
                        sample_id=sample_id,
                    )
                    result["original_filename"] = uploaded_file.name
                    result["batch_index"] = index
                    result["batch_id"] = batch_id.strip() or None
                except Exception as exc:  # noqa: BLE001
                    result = build_batch_failure_result(
                        inspection_id=sample_id,
                        original_filename=uploaded_file.name,
                        status="batch_item_failed",
                        message=f"批量样品分析失败：{exc}",
                        index=index,
                    )

                batch_results.append(result)
                progress_bar.progress(index / total_files)

            status_placeholder.success("批量实时分析完成。")
            st.session_state["batch_analysis_results"] = batch_results
            st.session_state["batch_analysis_batch_id"] = batch_id.strip() or None
            st.session_state["batch_analysis_file_count"] = total_files

    results = st.session_state.get("batch_analysis_results", [])
    if results:
        st.divider()
        render_batch_summary(results)
        render_batch_reinspection_hint(results)
        render_batch_results_table(results)
        render_batch_detail(results)


def render_sample_gallery(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Sample Gallery")
    st.markdown(
        "<div class='section-note'>展示已生成的检测和分割样例，不调用训练或预测脚本。</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "GC10-DET 用于验证缺陷类别识别与粗定位能力；Severstal 用于验证像素级分割、"
        "几何量化和风险报告生成能力。两个数据集按任务边界模块化使用，不进行混合训练。"
    )

    gc10_col, sev_col = st.columns([1, 1])

    with gc10_col:
        st.subheader("GC10 检测样例")
        with st.container(border=True):
            st.write("目标检测模块展示缺陷类别识别和粗定位结果，适合快速判断疑似缺陷位置。")
            st.caption("输出为检测框级别，边界精度有限。")
        if not GC10_PREDICTIONS_DIR.exists():
            st.warning(f"预测图片目录不存在：{GC10_PREDICTIONS_DIR.as_posix()}")
        else:
            gc10_images = list_image_files(GC10_PREDICTIONS_DIR)
            if not gc10_images:
                st.warning(f"预测图片目录中暂无可展示图片：{GC10_PREDICTIONS_DIR.as_posix()}")
            else:
                selected_gc10 = st.selectbox(
                    "选择 GC10 预测图片",
                    [path.name for path in gc10_images],
                    key="gallery_gc10_select",
                )
                show_image(GC10_PREDICTIONS_DIR / selected_gc10, caption=selected_gc10)

    with sev_col:
        st.subheader("Severstal 分割样例")
        with st.container(border=True):
            st.write("分割模块展示像素级 mask、叠加图和后续报告链路所需的几何量化基础。")
            st.caption("当前为 defect vs background 二分类分割。")
        if report_error:
            st.info(report_error)
        if not SEVERSTAL_PREDICTIONS_DIR.exists():
            st.warning(f"预测图片目录不存在：{SEVERSTAL_PREDICTIONS_DIR.as_posix()}")
            return

        image_ids = collect_severstal_sample_ids(report_df)
        if not image_ids:
            st.warning(f"未找到 Severstal 可展示样例：{SEVERSTAL_PREDICTIONS_DIR.as_posix()}")
            return

        selected_id = st.selectbox("选择 Severstal image_id", image_ids, key="gallery_severstal_select")
        overlay_path = SEVERSTAL_PREDICTIONS_DIR / f"{selected_id}_overlay.jpg"
        pred_mask_path = SEVERSTAL_PREDICTIONS_DIR / f"{selected_id}_pred_mask.png"
        original_path = SEVERSTAL_PREDICTIONS_DIR / f"{selected_id}_original.jpg"

        if overlay_path.exists():
            show_image(overlay_path, caption=f"{selected_id} overlay")
        elif pred_mask_path.exists():
            show_image(pred_mask_path, caption=f"{selected_id} predicted mask")
        elif original_path.exists():
            show_image(original_path, caption=f"{selected_id} original")
        else:
            st.info(f"{selected_id} 的 gallery 图片暂不可用。")

        with st.expander("查看完整四联图", expanded=False):
            render_severstal_images(selected_id)


def render_quant_metrics(row: pd.Series) -> None:
    st.subheader("量化指标")
    metric_columns = st.columns(4)
    metric_columns[0].metric("缺陷面积占比 Area Ratio", f"{float(row['predicted_area_ratio']):.4f}")
    metric_columns[1].metric("连通域数量 Components", f"{int(row['connected_component_count'])}")
    metric_columns[2].metric("最大连通域面积 Max Component", f"{int(row['max_component_area'])}")
    metric_columns[3].metric("风险分数 Risk Score", f"{float(row['risk_score']):.4f}")

    more_columns = st.columns(3)
    more_columns[0].metric("最大框宽度 BBox Width", f"{int(row['max_component_bbox_width'])}")
    more_columns[1].metric("最大框高度 BBox Height", f"{int(row['max_component_bbox_height'])}")
    more_columns[2].metric("延展性指标 Elongation", f"{float(row['elongation_ratio']):.4f}")


def render_sample_summary(row: pd.Series) -> None:
    risk_level = str(row["risk_level"]).strip().lower()
    priority = reinspection_priority_text(risk_level)
    risk_reason_zh = format_risk_reason_zh(row["risk_reason"])
    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-title">样品结论摘要</div>
            <div>风险等级：<span class="risk-pill {RISK_CLASS.get(risk_level, "risk-low")}">{risk_level}</span></div>
            <div style="margin-top:0.55rem;">主要风险来源：{risk_reason_zh}</div>
            <div style="margin-top:0.55rem;">复检优先级说明：{priority}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_report_text(row: pd.Series) -> None:
    st.subheader("风险等级")
    render_risk_label(row["risk_level"])
    st.caption(f"主要风险来源：{format_risk_reason_zh(row['risk_reason'])}")

    with st.container():
        st.subheader("材料解释")
        st.write(row["material_interpretation"])

    with st.container():
        st.subheader("工艺风险提示")
        st.write(row["process_risk_hint"])

    with st.container():
        st.subheader("复检建议")
        st.write(row["reinspection_suggestion"])


def recommend_report_samples(report_df: pd.DataFrame) -> tuple[str | None, str | None]:
    if report_df.empty:
        return None, None

    report = report_df.copy()
    report["risk_level_normalized"] = report["risk_level"].astype(str).str.lower()

    medium_rows = report.loc[report["risk_level_normalized"] == "medium"]
    if not medium_rows.empty:
        medium_or_highlight = medium_rows.sort_values("risk_score", ascending=False).iloc[0]
    else:
        medium_or_highlight = report.sort_values("risk_score", ascending=False).iloc[0]

    low_rows = report.loc[report["risk_level_normalized"] == "low"]
    low_sample = None
    if not low_rows.empty:
        low_sample = low_rows.sort_values("risk_score", ascending=True).iloc[0]

    return str(medium_or_highlight["image_id"]), None if low_sample is None else str(low_sample["image_id"])


def render_recommended_samples(report_df: pd.DataFrame) -> None:
    recommended_medium, recommended_low = recommend_report_samples(report_df)
    if recommended_medium is None and recommended_low is None:
        return

    st.subheader("推荐展示样品")
    st.caption("优先推荐一个中风险样品；如果没有中风险样品，则推荐当前风险分数最高的样品。低风险样品用于对比展示。")

    medium_col, low_col = st.columns(2)
    with medium_col:
        with st.container(border=True):
            st.markdown("**推荐中风险样品**")
            if recommended_medium:
                st.code(recommended_medium, language="text")
                if st.button("选择推荐中风险样品", key="use_recommended_medium"):
                    st.session_state["report_image_select"] = recommended_medium
            else:
                st.info("暂无可推荐样品。")

    with low_col:
        with st.container(border=True):
            st.markdown("**推荐低风险样品**")
            if recommended_low:
                st.code(recommended_low, language="text")
                if st.button("选择推荐低风险样品", key="use_recommended_low"):
                    st.session_state["report_image_select"] = recommended_low
            else:
                st.info("当前报告中没有 low 样品。")


def safe_report_filename(image_id: str) -> str:
    safe_id = SAFE_FILENAME_PATTERN.sub("_", str(image_id)).strip("._-")
    if not safe_id:
        safe_id = "sample"
    return f"materialinspect_report_{safe_id}.md"


def render_report_export(row: pd.Series) -> None:
    st.subheader("导出报告")
    st.info("该报告基于已生成样例结果，不重新训练模型，不重新生成预测，不修改 CSV。")
    markdown_report = build_markdown_report(row.to_dict())
    image_id = str(row["image_id"])
    st.download_button(
        "下载 Markdown 质检报告",
        data=markdown_report,
        file_name=safe_report_filename(image_id),
        mime="text/markdown",
        key=f"download_report_{safe_report_filename(image_id)}",
    )


def render_inspection_report(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Inspection Report")
    st.markdown(
        "<div class='section-note'>按 image_id 查看分割样例、量化指标、风险等级和辅助复检建议。</div>",
        unsafe_allow_html=True,
    )

    if report_error:
        st.warning(report_error)
        return
    if report_df is None or report_df.empty:
        st.info("inspection_report.csv 为空，暂无可展示报告。")
        return

    image_ids = report_df["image_id"].astype(str).tolist()
    render_recommended_samples(report_df)
    selected_image_id = st.selectbox("选择 Severstal image_id", image_ids, key="report_image_select")
    selected_row = report_df.loc[report_df["image_id"].astype(str) == selected_image_id].iloc[0]

    image_col, report_col = st.columns([1.4, 1])
    with image_col:
        render_severstal_images(selected_image_id)
    with report_col:
        render_sample_summary(selected_row)
        render_quant_metrics(selected_row)
        st.divider()
        render_report_text(selected_row)

    with st.expander("查看原始报告字段", expanded=False):
        st.dataframe(selected_row[NUMERIC_REPORT_FIELDS + ["risk_level", "risk_reason"]].to_frame("value"), use_container_width=True)

    st.markdown(
        """
        <div class="boundary-box">
        本报告用于辅助质检和复检优先级排序，不等同于工业判废标准；
        不预测材料强度、疲劳寿命或腐蚀速率；不做确定性工艺追溯；
        几何参数来自预测 mask，单位为像素尺度。
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_report_export(selected_row)


def render_realtime_reports() -> None:
    st.header("Realtime Reports")
    st.markdown(
        "<div class='section-note'>用于查看实时分析历史、图像产物和辅助质检报告。该页面只读取 runtime 记录，不重新运行推理。</div>",
        unsafe_allow_html=True,
    )

    history_df = load_realtime_history_df()
    if history_df.empty:
        st.info("暂无实时分析记录，请先进入 Upload & Analyze 或 Batch Analyze 完成一次实时分析。")
        return

    st.markdown("<div class='section-title'>历史记录</div>", unsafe_allow_html=True)
    render_realtime_history_table(history_df)
    selected_index = st.selectbox(
        "选择实时分析记录",
        list(range(len(history_df))),
        format_func=lambda idx: (
            f"{history_df.loc[idx, 'created_at'] or '未知时间'} | "
            f"{history_df.loc[idx, 'inspection_id'] or '未知编号'}"
        ),
        key="realtime_report_select",
    )
    selected = history_df.loc[selected_index].to_dict()

    st.markdown("<div class='section-title'>样品摘要</div>", unsafe_allow_html=True)
    summary_fields = [
        "inspection_id",
        "created_at",
        "original_filename",
        "risk_level",
        "risk_score",
        "predicted_area_ratio",
        "connected_component_count",
        "image_path",
        "pred_mask_path",
        "overlay_path",
        "report_path",
    ]
    st.dataframe(pd.DataFrame({field: [selected.get(field)] for field in summary_fields}), use_container_width=True)

    st.markdown("<div class='section-title'>图像产物</div>", unsafe_allow_html=True)
    image_columns = st.columns(3)
    with image_columns[0]:
        render_artifact_image(selected.get("image_path"), "实时原图")
    with image_columns[1]:
        render_artifact_image(selected.get("pred_mask_path"), "实时 pred_mask")
    with image_columns[2]:
        render_artifact_image(selected.get("overlay_path"), "实时 overlay")

    report_path = selected.get("report_path")
    if not report_path:
        st.warning("该记录没有 report_path。")
        return
    if not Path(str(report_path)).exists():
        st.warning(f"报告文件不存在：{report_path}")
        return

    report_text = safe_read_text(report_path)
    if report_text is None:
        return

    st.markdown("<div class='section-title'>Markdown 报告预览</div>", unsafe_allow_html=True)
    st.markdown(report_text)
    inspection_id = str(selected.get("inspection_id") or "realtime")
    st.download_button(
        "下载实时 Markdown 报告",
        data=report_text,
        file_name=f"materialinspect_realtime_report_{inspection_id}.md",
        mime="text/markdown",
        key=f"download_realtime_history_report_{selected_index}",
    )


def render_demo_script() -> None:
    st.header("Demo Script / 答辩演示流程")
    st.markdown(
        "<div class='section-note'>正式答辩推荐路线，用于说明实时分析闭环、批量初筛能力和系统边界。</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="summary-card">
            <div class="summary-title">答辩核心表达</div>
            本项目不是简单的图像分类或检测框展示，而是将金属表面图像转化为可定位、可量化、可解释、可归档的质量风险信息，
            实现从缺陷识别到辅助复检决策的闭环。
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Step 1：Dashboard 总览", expanded=True):
        st.write("展示系统定位、能力闭环、实时分析统计、风险分布和模型能力概览。")
        st.write("重点说明系统已经从离线样例展示升级为可读取 runtime history 的质检工作台。")

    with st.expander("Step 2：单图实时分析", expanded=True):
        st.write("进入 Upload & Analyze，上传一张金属表面图片并点击开始实时分析。")
        st.write(
            "展示原图、真实 U-Net pred_mask、overlay、图像尺寸链路、量化指标、风险等级和 Markdown 报告下载。"
        )

    with st.expander("Step 3：批量分析", expanded=True):
        st.write("进入 Batch Analyze，上传 2-3 张金属表面图片，启动批量实时分析。")
        st.write("展示批量结果表、成功/失败数量、风险分布和复检优先级提示。")

    with st.expander("Step 4：报告中心", expanded=True):
        st.write("进入 Realtime Reports，选择一条实时记录。")
        st.write("展示历史记录、样品摘要、原图、pred_mask、overlay、Markdown 报告预览和下载按钮。")

    with st.expander("Step 5：模型与边界", expanded=True):
        st.write("进入 Model & Limitations，说明 GC10 与 Severstal 指标、实时推理输入尺度和后处理方式。")
        st.warning(
            "强调系统用于辅助质检和复检优先级排序；几何量为像素尺度；风险评分是启发式排序；"
            "不作为最终判废依据，不预测强度、疲劳寿命或腐蚀速率，不做确定性工艺追溯。"
        )


def render_model_limitations(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Model & Limitations")
    st.markdown(
        "<div class='section-note'>说明当前模型能力、实时推理链路和系统适用边界。</div>",
        unsafe_allow_html=True,
    )

    model_col, boundary_col = st.columns(2)
    with model_col:
        st.subheader("模型与指标")
        with st.container(border=True):
            st.markdown("**GC10-DET + YOLOv8n**")
            render_metric_row(GC10_METRICS)
            st.caption("用于缺陷类别识别与粗定位能力验证。")
        with st.container(border=True):
            st.markdown("**Severstal + U-Net Binary Segmentation**")
            render_metric_row(SEVERSTAL_METRICS, precision=6)
            st.caption("用于像素级二分类缺陷分割能力验证。")

        st.subheader("当前真实推理能力")
        with st.container(border=True):
            st.write("- 实时分割：Severstal U-Net")
            st.write("- 输入尺度：512x256")
            st.write("- 后处理：sigmoid + threshold=0.5")
            st.write("- 几何量：来自预测 mask，当前为像素尺度结果")
            st.write("- 实时结果：只有真实推理成功后才生成 mask、overlay、风险评分和报告")

    with boundary_col:
        st.subheader("适用边界")
        with st.container(border=True):
            st.write("- 用于辅助质检和复检优先级排序。")
            st.write("- 不作为企业最终接收或拒收依据。")
            st.write("- 不预测材料强度、疲劳寿命或腐蚀速率。")
            st.write("- 不做确定性工艺追溯。")
            st.write("- 真实工业部署需要企业数据、标尺校准、专家复核和现场质检标准对齐。")

        st.subheader("风险评分说明")
        with st.container(border=True):
            st.write(
                "风险评分为启发式复检优先级排序，基于预测缺陷面积占比、连通域数量、"
                "最大连通域面积和延展性指标综合计算。"
            )
            st.write("该评分不等同于工业判废标准，也不表示材料失效概率。")

    st.divider()
    st.subheader("输入输出文件")
    path_columns = st.columns(3)
    path_columns[0].code(GC10_PREDICTIONS_DIR.as_posix(), language="text")
    path_columns[1].code(SEVERSTAL_REPORT_CSV.as_posix(), language="text")
    path_columns[2].code(SEVERSTAL_PREDICTIONS_DIR.as_posix(), language="text")

    with st.expander("运行与复现说明", expanded=False):
        st.write("启动命令：")
        st.code("streamlit run app/streamlit_app.py", language="powershell")
        st.write("离线展示页面读取已保存在 results/ 下的样例；实时分析页面读取本地 checkpoint 并将运行产物写入 runtime/。")
        if report_error:
            st.info(report_error)
        elif report_df is not None:
            st.write(f"当前可读取报告样例数：{len(report_df)}")


def main() -> None:
    configure_page()
    render_header()

    report_df, report_error = read_report()

    dashboard_tab, upload_tab, batch_tab, realtime_tab, gallery_tab, report_tab, model_tab, demo_tab = st.tabs(
        [
            "Dashboard",
            "Upload & Analyze",
            "Batch Analyze",
            "Realtime Reports",
            "Sample Gallery",
            "Inspection Report",
            "Model & Limitations",
            "Demo Script",
        ]
    )
    with dashboard_tab:
        render_dashboard(report_df, report_error)
    with upload_tab:
        render_upload_analyze()
    with batch_tab:
        render_batch_analyze()
    with realtime_tab:
        render_realtime_reports()
    with gallery_tab:
        render_sample_gallery(report_df, report_error)
    with report_tab:
        render_inspection_report(report_df, report_error)
    with model_tab:
        render_model_limitations(report_df, report_error)
    with demo_tab:
        render_demo_script()


if __name__ == "__main__":
    main()
