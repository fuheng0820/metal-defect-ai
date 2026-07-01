"""Minimal Streamlit demo for metal defect baselines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

GC10_PREDICTIONS_DIR = Path("results/gc10_yolo_baseline/predictions")
SEVERSTAL_REPORT_CSV = Path("results/severstal_segmentation_baseline/inspection_report.csv")
SEVERSTAL_PREDICTIONS_DIR = Path("results/severstal_segmentation_baseline/predictions")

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


@st.cache_data
def load_inspection_report(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def render_gc10_tab() -> None:
    st.subheader("GC10 缺陷检测展示")

    st.markdown(
        """
        - **模块**：GC10-DET + YOLOv8n
        - **功能**：金属表面缺陷类别识别与粗定位
        - **指标**：mAP@0.5 = 0.6966，mAP@0.5:0.95 = 0.353，Precision = 0.6741，Recall = 0.6608
        - **边界**：该模块用于缺陷粗定位，边界精度有限，后续由分割模块提供像素级量化。
        """
    )

    if not GC10_PREDICTIONS_DIR.exists():
        st.warning(f"预测目录不存在：{GC10_PREDICTIONS_DIR.as_posix()}")
        return

    prediction_images = list_image_files(GC10_PREDICTIONS_DIR)
    if not prediction_images:
        st.warning(f"预测目录中没有可展示图片：{GC10_PREDICTIONS_DIR.as_posix()}")
        return

    selected_name = st.selectbox(
        "选择 GC10 预测图片",
        [path.name for path in prediction_images],
        key="gc10_prediction_select",
    )
    selected_path = GC10_PREDICTIONS_DIR / selected_name
    show_image(selected_path, caption=selected_name)


def severstal_sample_paths(image_id: str) -> dict[str, Path]:
    return {
        "原图": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_original.jpg",
        "真实 mask": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_true_mask.png",
        "预测 mask": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_pred_mask.png",
        "overlay": SEVERSTAL_PREDICTIONS_DIR / f"{image_id}_overlay.jpg",
    }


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
                st.info(f"{title} 不存在")


def render_report_fields(row: pd.Series) -> None:
    numeric_fields = [
        "predicted_area_ratio",
        "connected_component_count",
        "max_component_area",
        "max_component_bbox_width",
        "max_component_bbox_height",
        "elongation_ratio",
        "risk_score",
    ]
    st.markdown("#### 量化与风险字段")
    st.dataframe(row[numeric_fields + ["risk_level", "risk_reason"]].to_frame("value"), use_container_width=True)

    st.markdown("#### 材料解释")
    st.write(row["material_interpretation"])

    st.markdown("#### 工艺风险提示")
    st.write(row["process_risk_hint"])

    st.markdown("#### 复检建议")
    st.write(row["reinspection_suggestion"])


def render_severstal_tab() -> None:
    st.subheader("Severstal 风险报告展示")

    st.markdown(
        """
        - 当前 Severstal 报告基于 20 张预测样例；
        - 风险评分为启发式辅助排序；
        - 不等同于工业判废标准；
        - 不做材料性能预测；
        - 不做确定性工艺追溯；
        - 几何参数来自预测 mask，单位为 256×512 输出尺度下的像素单位。
        """
    )

    if not SEVERSTAL_REPORT_CSV.exists():
        st.warning(f"报告文件不存在：{SEVERSTAL_REPORT_CSV.as_posix()}")
        return

    try:
        report_df = load_inspection_report(SEVERSTAL_REPORT_CSV.as_posix())
    except Exception as exc:  # noqa: BLE001
        st.error(f"无法读取报告文件：{exc}")
        return

    missing_fields = [field for field in ["image_id", *REPORT_FIELDS] if field not in report_df.columns]
    if missing_fields:
        st.error("报告文件缺少字段：" + "，".join(missing_fields))
        return
    if report_df.empty:
        st.warning("报告文件为空，暂无可展示样例。")
        return

    image_ids = report_df["image_id"].astype(str).tolist()
    selected_image_id = st.selectbox("选择 Severstal image_id", image_ids, key="severstal_image_select")
    selected_row = report_df.loc[report_df["image_id"].astype(str) == selected_image_id].iloc[0]

    render_severstal_images(selected_image_id)
    render_report_fields(selected_row)


def main() -> None:
    st.set_page_config(page_title="Metal Defect AI Demo", layout="wide")
    st.title("Metal Defect AI 最小展示 Demo")
    st.caption("只读取已有实验结果，不训练模型，不生成新预测。")

    gc10_tab, severstal_tab = st.tabs(["GC10 缺陷检测展示", "Severstal 风险报告展示"])
    with gc10_tab:
        render_gc10_tab()
    with severstal_tab:
        render_severstal_tab()


if __name__ == "__main__":
    main()
