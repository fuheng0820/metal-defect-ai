"""Commercial Streamlit MVP for the metal defect inspection prototype."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import streamlit as st
from PIL import Image

from src.services.export_service import build_markdown_report
from src.services.inference_service import check_model_availability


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
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .app-subtitle {
            color: #475569;
            font-size: 1.05rem;
            margin-top: -0.5rem;
            margin-bottom: 1.2rem;
        }
        .section-note {
            color: #64748b;
            font-size: 0.95rem;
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
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1rem;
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
        "<div class='app-subtitle'>金属表面缺陷智能检测、量化表征与风险评估系统</div>",
        unsafe_allow_html=True,
    )
    st.caption("当前界面只读取已生成的结果样例，不训练模型，不修改权重，不重新生成 CSV。")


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


def render_dashboard(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Dashboard")
    st.markdown(
        "<div class='section-note'>从检测、分割、几何量化到复检优先级建议的封闭展示链路。</div>",
        unsafe_allow_html=True,
    )
    st.info("本系统将金属表面图像转化为缺陷定位、像素级量化、风险分级与辅助质检报告。")
    st.info("核心价值：把缺陷图像转化为可定位、可量化、可解释、可归档的质量风险信息。")
    st.info(
        "推荐答辩顺序：Dashboard → Demo Script → Upload & Analyze → Sample Gallery → "
        "Inspection Report → 导出报告 → Model & Limitations"
    )
    st.success("Competition MVP v1.0")
    st.caption("当前版本为离线结果展示和报告生成版本；实时推理流程尚未启用。")

    gc10_images = list_image_files(GC10_PREDICTIONS_DIR)
    severstal_images = list_image_files(SEVERSTAL_PREDICTIONS_DIR)
    report_count = 0 if report_df is None else len(report_df)

    with st.container():
        top_metrics = st.columns(4)
        render_metric_card(top_metrics[0], "GC10 样例数", len(gc10_images), "已有检测预测图")
        render_metric_card(top_metrics[1], "Severstal 图像文件数", len(severstal_images), "四联图展示文件")
        render_metric_card(top_metrics[2], "报告样例数", report_count, "inspection_report.csv 行数")
        render_metric_card(top_metrics[3], "展示模式", "离线结果展示", "Offline Result Review，不调用训练或预测脚本。")

    st.divider()

    gc10_col, sev_col = st.columns(2)
    with gc10_col:
        st.subheader("GC10-DET + YOLOv8n")
        render_metric_row(GC10_METRICS)
        with st.expander("模块定位", expanded=True):
            st.write("用于金属表面缺陷类别识别与粗定位，输出检测框和类别信息。")
            st.write("检测框边界精度有限，像素级面积和形貌量化由分割模块提供。")

    with sev_col:
        st.subheader("Severstal + U-Net Binary Segmentation")
        render_metric_row(SEVERSTAL_METRICS, precision=6)
        with st.expander("模块定位", expanded=True):
            st.write("用于缺陷区域二分类分割，并基于预测 mask 提取面积、连通域和延展性指标。")
            st.write("当前输出尺度为 256x512，几何量为该尺度下的像素单位。")

    st.divider()
    st.subheader("Risk Distribution")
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


def render_uploaded_image_preview(uploaded_file) -> Image.Image | None:
    if uploaded_file is None:
        st.info("请上传一张金属表面图片以查看输入信息和本地推理条件。")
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


def render_upload_analysis_status(uploaded: bool) -> None:
    st.subheader("Analysis Status")
    if not uploaded:
        st.write("等待上传图像。")
        return

    st.write("图像已上传。")
    st.write("本阶段仅完成输入检查和模型可用性检查。")
    st.write("未生成检测框。")
    st.write("未生成分割 mask。")
    st.write("未生成风险等级。")
    st.write("未生成质检报告。")
    st.info("请前往 Sample Gallery 或 Inspection Report 查看已生成样例的完整流程。")


def render_upload_analyze() -> None:
    st.header("Upload & Analyze")
    st.write(
        "上传一张金属表面图像，系统将检查本地推理条件。当前 GitHub 展示版默认使用已生成样例回放；"
        "如果本地存在模型权重，可在后续阶段接入实时推理。"
    )

    status = check_model_availability()
    render_model_status(status)

    st.divider()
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
        render_upload_analysis_status(image is not None)

    st.markdown(
        """
        <div class="boundary-box">
        当前上传入口用于产品交互展示和本地推理条件检查。未检测到权重或未启用推理流程时，
        系统不会对上传图片生成缺陷类别、mask、风险等级或材料解释，避免产生未经模型验证的结论。
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def render_demo_script() -> None:
    st.header("Demo Script / 答辩演示流程")
    st.markdown(
        "<div class='section-note'>用于现场答辩的推荐讲解顺序，帮助评委快速理解项目闭环和边界。</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Step 1：项目定位", expanded=True):
        st.write(
            "本系统面向金属表面缺陷图像，将图像结果转化为缺陷定位、像素级量化、"
            "风险分级和辅助质检报告。"
        )

    with st.expander("Step 2：模型结果展示", expanded=True):
        st.write("打开 Sample Gallery，展示 GC10 检测样例和 Severstal 分割样例。")
        st.write("GC10-DET 用于验证缺陷类别识别与粗定位能力。")
        st.write("Severstal 用于验证像素级分割、几何量化和报告生成能力。")
        st.write("两个数据集按任务边界模块化使用，不进行混合训练。")

    with st.expander("Step 3：单样品质检报告", expanded=True):
        st.write(
            "打开 Inspection Report，选择推荐样品，展示原图、mask、overlay、量化指标、"
            "风险等级、材料解释、工艺风险提示和复检建议。"
        )

    with st.expander("Step 4：报告导出", expanded=True):
        st.write("在 Inspection Report 页面下载 Markdown 辅助质检报告，用于归档和人工复核。")

    with st.expander("Step 5：边界声明", expanded=True):
        st.warning(
            "本系统用于辅助质检和复检优先级排序；不等同于工业判废标准；"
            "不预测材料强度、疲劳寿命或腐蚀速率；不做确定性工艺追溯；"
            "真实工业部署需要企业标注、质检结论、标尺或成像分辨率校准。"
        )


def render_model_limitations(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Model & Limitations")

    model_col, boundary_col = st.columns(2)
    with model_col:
        st.subheader("模型与指标")
        with st.container():
            st.markdown("**GC10-DET + YOLOv8n**")
            render_metric_row(GC10_METRICS)
        with st.container():
            st.markdown("**Severstal + U-Net Binary Segmentation**")
            render_metric_row(SEVERSTAL_METRICS, precision=6)

    with boundary_col:
        st.subheader("适用边界")
        st.info(
            "当前系统用于辅助质检展示和复检优先级排序；检测模块提供缺陷类别识别与粗定位，"
            "分割模块提供预测 mask 和几何量化。"
        )
        st.warning(
            "边界说明：\n"
            "- 风险评分为启发式排序方法，需要结合人工复检、企业质检结论或专家标注进一步校准。\n"
            "- 系统不作为企业最终接收或拒收依据。\n"
            "- 系统不进行材料强度、疲劳寿命或腐蚀速率推断。\n"
            "- 系统不进行确定性工艺追溯。\n"
            "- 几何参数来自预测 mask，单位为 256x512 输出尺度下的像素单位。\n"
            "- 延展性指标用于描述最大连通域外接框的细长程度，风险评分中会进行上限裁剪，避免单一极端形貌支配总分。"
        )

    st.divider()
    st.subheader("输入输出文件")
    path_columns = st.columns(3)
    path_columns[0].code(GC10_PREDICTIONS_DIR.as_posix(), language="text")
    path_columns[1].code(SEVERSTAL_REPORT_CSV.as_posix(), language="text")
    path_columns[2].code(SEVERSTAL_PREDICTIONS_DIR.as_posix(), language="text")

    with st.expander("运行与复现说明", expanded=False):
        st.write("启动命令：")
        st.code("streamlit run app/streamlit_app.py", language="powershell")
        st.write("该界面不需要原始数据集或模型权重即可展示已保存在 results/ 下的样例。")
        if report_error:
            st.info(report_error)
        elif report_df is not None:
            st.write(f"当前可读取报告样例数：{len(report_df)}")


def main() -> None:
    configure_page()
    render_header()

    report_df, report_error = read_report()

    dashboard_tab, upload_tab, gallery_tab, report_tab, demo_tab, model_tab = st.tabs(
        [
            "Dashboard",
            "Upload & Analyze",
            "Sample Gallery",
            "Inspection Report",
            "Demo Script",
            "Model & Limitations",
        ]
    )
    with dashboard_tab:
        render_dashboard(report_df, report_error)
    with upload_tab:
        render_upload_analyze()
    with gallery_tab:
        render_sample_gallery(report_df, report_error)
    with report_tab:
        render_inspection_report(report_df, report_error)
    with demo_tab:
        render_demo_script()
    with model_tab:
        render_model_limitations(report_df, report_error)


if __name__ == "__main__":
    main()
