"""Commercial Streamlit MVP for the metal defect inspection prototype."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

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

    gc10_images = list_image_files(GC10_PREDICTIONS_DIR)
    severstal_images = list_image_files(SEVERSTAL_PREDICTIONS_DIR)
    report_count = 0 if report_df is None else len(report_df)

    with st.container():
        top_metrics = st.columns(4)
        top_metrics[0].metric("GC10 预测样例", len(gc10_images))
        top_metrics[1].metric("Severstal 图像文件", len(severstal_images))
        top_metrics[2].metric("报告样例数量", report_count)
        top_metrics[3].metric("当前展示模式", "Results only")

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


def render_sample_gallery(report_df: pd.DataFrame | None, report_error: str | None) -> None:
    st.header("Sample Gallery")
    st.markdown(
        "<div class='section-note'>展示已生成的检测和分割样例，不调用训练或预测脚本。</div>",
        unsafe_allow_html=True,
    )

    gc10_col, sev_col = st.columns([1, 1])

    with gc10_col:
        st.subheader("GC10 检测样例")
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
    metric_columns[0].metric("Area Ratio", f"{float(row['predicted_area_ratio']):.4f}")
    metric_columns[1].metric("Components", f"{int(row['connected_component_count'])}")
    metric_columns[2].metric("Max Component", f"{int(row['max_component_area'])}")
    metric_columns[3].metric("Risk Score", f"{float(row['risk_score']):.4f}")

    more_columns = st.columns(3)
    more_columns[0].metric("BBox Width", f"{int(row['max_component_bbox_width'])}")
    more_columns[1].metric("BBox Height", f"{int(row['max_component_bbox_height'])}")
    more_columns[2].metric("Elongation", f"{float(row['elongation_ratio']):.4f}")


def render_report_text(row: pd.Series) -> None:
    st.subheader("风险等级")
    render_risk_label(row["risk_level"])
    st.caption(f"risk_reason: {row['risk_reason']}")

    with st.container():
        st.subheader("材料解释")
        st.write(row["material_interpretation"])

    with st.container():
        st.subheader("工艺风险提示")
        st.write(row["process_risk_hint"])

    with st.container():
        st.subheader("复检建议")
        st.write(row["reinspection_suggestion"])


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
    selected_image_id = st.selectbox("选择 Severstal image_id", image_ids, key="report_image_select")
    selected_row = report_df.loc[report_df["image_id"].astype(str) == selected_image_id].iloc[0]

    image_col, report_col = st.columns([1.4, 1])
    with image_col:
        render_severstal_images(selected_image_id)
    with report_col:
        render_quant_metrics(selected_row)
        st.divider()
        render_report_text(selected_row)

    with st.expander("查看原始报告字段", expanded=False):
        st.dataframe(selected_row[NUMERIC_REPORT_FIELDS + ["risk_level", "risk_reason"]].to_frame("value"), use_container_width=True)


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
        st.write("当前系统用于辅助质检展示和复检优先级排序。")
        st.write("检测模块提供缺陷类别识别与粗定位，分割模块提供预测 mask 和几何量化。")
        st.write("风险评分为启发式排序方法，需要结合人工复检、企业质检结论或专家标注进一步校准。")
        st.write("系统不作为企业最终接收或拒收依据。")
        st.write("系统不进行材料性能推断。")
        st.write("系统不进行确定性工艺追溯。")
        st.write("几何参数来自预测 mask，单位为 256x512 输出尺度下的像素单位。")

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

    dashboard_tab, gallery_tab, report_tab, model_tab = st.tabs(
        ["Dashboard", "Sample Gallery", "Inspection Report", "Model & Limitations"]
    )
    with dashboard_tab:
        render_dashboard(report_df, report_error)
    with gallery_tab:
        render_sample_gallery(report_df, report_error)
    with report_tab:
        render_inspection_report(report_df, report_error)
    with model_tab:
        render_model_limitations(report_df, report_error)


if __name__ == "__main__":
    main()
