"""Single-image analysis page."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional

import numpy as np
import streamlit as st

from web.annotations import build_final_annotation
from web.components import (
    info_note,
    missing_box,
    render_classification_diagnosis,
    render_final_annotation,
    render_image_export,
    render_intensity_breakdown,
    render_image_metrics,
    render_input_meta,
    render_probabilities,
    render_quality,
    render_reliability,
    render_visual_triptych,
    section_title,
)
from web.contracts import ContractError
from web.core_adapter import (
    CoreCallError,
    CoreUnavailable,
    analyze_image,
    get_core_status,
)
from web.data import (
    ckplus_frame_name,
    decode_image_bytes,
    find_ckplus_zip,
    get_ckplus_catalog,
    load_ckplus_frame,
)


def _set_image_input(
    image: np.ndarray,
    meta: Dict[str, Any],
    input_id: str,
) -> None:
    if st.session_state.get("image_input_id") != input_id:
        st.session_state.pop("image_latest_analysis", None)
        st.session_state.pop("image_latest_meta", None)
    st.session_state["image_input"] = image
    st.session_state["image_input_meta"] = meta
    st.session_state["image_input_id"] = input_id


def _clear_image_input() -> None:
    for key in (
        "image_input",
        "image_input_meta",
        "image_input_id",
        "image_latest_analysis",
        "image_latest_meta",
    ):
        st.session_state.pop(key, None)


def _render_ckplus_picker() -> None:
    archive = find_ckplus_zip()
    if archive is None:
        st.error(
            "未找到 CK+ 图像压缩包。预期位置："
            "CK+/data/extended-cohn-kanade-images.zip"
        )
        return

    with st.spinner("正在读取 CK+ 目录，仅访问压缩包，不解压原始数据…"):
        subjects, sequences = get_ckplus_catalog()
    if not subjects:
        st.error("压缩包存在，但目录中没有找到符合 CK+ 命名规则的图像。")
        return

    st.caption(
        f"数据源：{archive.name} · {len(subjects)} 位受试者 · "
        "图像按需在内存读取"
    )
    columns = st.columns([1, 1, 1.2, 1])
    with columns[0]:
        subject = st.selectbox("受试者", subjects, key="ck_subject")
    available_sequences = sorted(sequences[subject])
    with columns[1]:
        sequence = st.selectbox(
            "序列",
            available_sequences,
            key="ck_sequence",
        )
    with columns[2]:
        position_label = st.selectbox(
            "序列位置",
            ["末帧（通常接近峰值）", "中间帧", "首帧（通常接近中性）"],
            key="ck_position",
        )
    frame_names = sequences[subject][sequence]
    frame_name, frame_number = ckplus_frame_name(
        subject,
        sequence,
        {"末帧（通常接近峰值）": "last", "中间帧": "middle", "首帧（通常接近中性）": "first"}[
            position_label
        ],
    )
    with columns[3]:
        st.metric("图像尺寸", "640×490", "CK+ 原始规格")
    st.caption(
        f"当前序列共 {len(frame_names)} 帧；本次选择第 {frame_number} 帧。"
        f" 文件：{frame_name or '未找到'}"
    )
    if st.button(
        "加载这张 CK+ 示例",
        type="primary",
        width="stretch",
        key="load_ckplus",
    ):
        image, meta = load_ckplus_frame(
            subject,
            sequence,
            {
                "末帧（通常接近峰值）": "last",
                "中间帧": "middle",
                "首帧（通常接近中性）": "first",
            }[position_label],
        )
        if image is None:
            st.error("未能从 CK+ 压缩包读取该帧。")
        else:
            meta["来源"] = "CK+ 示例"
            _set_image_input(image, meta, meta["archive_entry"])
            st.success("CK+ 示例已载入。可在下方输入预览中确认，然后运行分析。")


def _render_upload_picker() -> None:
    uploaded = st.file_uploader(
        "上传真实场景图片",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="real_image_upload",
        help="建议正脸、光线均匀，人脸占画面较大。EXIF 方向会自动校正。",
    )
    if uploaded is None:
        if st.session_state.get("image_input_meta", {}).get("来源") == "本地上传图片":
            _clear_image_input()
        missing_box("尚未选择图片。上传后会先显示原图，再由核心算法进行处理。")
        return
    try:
        content = uploaded.getvalue()
        image = decode_image_bytes(content)
    except Exception as exc:
        st.error(f"图片无法解码：{exc}")
        return
    input_id = hashlib.sha1(content).hexdigest()
    _set_image_input(
        image,
        {
            "来源": "本地上传图片",
            "文件名": uploaded.name,
            "文件大小": f"{len(content) / 1024:.1f} KB",
            "尺寸": f"{image.shape[1]}×{image.shape[0]}",
        },
        input_id,
    )


def _render_camera_picker() -> None:
    captured = st.camera_input(
        "使用本地摄像头拍照",
        key="image_camera",
        help="浏览器会请求摄像头权限。照片只在当前本地应用中处理。",
    )
    if captured is None:
        if st.session_state.get("image_input_meta", {}).get("来源") == "摄像头拍照":
            _clear_image_input()
        missing_box("尚未拍照。允许摄像头权限后，点击拍摄按钮。")
        return
    try:
        content = captured.getvalue()
        image = decode_image_bytes(content)
    except Exception as exc:
        st.error(f"摄像头照片无法解码：{exc}")
        return
    input_id = "camera:" + hashlib.sha1(content).hexdigest()
    _set_image_input(
        image,
        {
            "来源": "摄像头拍照",
            "文件大小": f"{len(content) / 1024:.1f} KB",
            "尺寸": f"{image.shape[1]}×{image.shape[0]}",
        },
        input_id,
    )


def _run_analysis(image: np.ndarray, meta: Dict[str, Any]) -> None:
    progress = st.progress(0.0, text="准备图片分析")
    status_line = st.empty()

    def on_progress(value: float, message: str) -> None:
        safe_value = min(max(float(value), 0.0), 1.0)
        progress.progress(safe_value, text=message)
        status_line.caption(message)

    try:
        analysis = analyze_image(
            image,
            context={
                "schema_version": 1,
                "input_source": meta.get("来源", "unknown"),
                "input_meta": meta,
            },
            progress_callback=on_progress,
        )
    except (CoreUnavailable, CoreCallError, ContractError, ValueError) as exc:
        progress.empty()
        status_line.empty()
        st.error(str(exc))
        with st.expander("核心接口约定"):
            st.code(
                "src.app_service.analyze_image(\n"
                "    image_rgb, context=None, progress_callback=None\n"
                ") -> dict",
                language="python",
            )
        return
    except Exception as exc:
        progress.empty()
        status_line.empty()
        st.error(f"图片分析出现未预期错误：{exc}")
        return

    progress.progress(1.0, text="图片分析完成")
    st.session_state["image_latest_analysis"] = analysis
    st.session_state["image_latest_meta"] = dict(meta)


def render() -> None:
    section_title("输入一张图", "CK+ 数据集帧 / 本地真实图片 / 摄像头拍照")
    info_note(
        "先选择输入并确认预览。点击运行后，全部输出在下方单独区域展示："
        "人脸框、关键点、对齐人脸、类别、置信度、概率、强度和图像质量。"
    )

    source = st.radio(
        "输入来源",
        ["CK+ 示例", "本地上传图片", "摄像头拍照"],
        horizontal=True,
        key="image_source",
        label_visibility="collapsed",
    )
    if st.session_state.get("image_active_source") != source:
        _clear_image_input()
        st.session_state["image_active_source"] = source
    if source == "CK+ 示例":
        _render_ckplus_picker()
        st.caption("CK+ 是数据集演示输入，不能替代原始真实照片验收。")
    elif source == "本地上传图片":
        _render_upload_picker()
        st.caption("本地上传是原始真实照片的验收入口；请使用手机或相机原图，不使用截图裁剪。")
    else:
        _render_camera_picker()
        st.caption(
            "摄像头验收入口：浏览器无法自动区分物理摄像头与虚拟设备，"
            "现场需人工确认设备来源。"
        )

    image: Optional[np.ndarray] = st.session_state.get("image_input")
    meta: Dict[str, Any] = st.session_state.get("image_input_meta", {})
    if image is not None and meta.get("来源") != source:
        image = None
        meta = {}

    section_title("输入预览", "确认方向、人脸位置与画面清晰度")
    if image is None:
        missing_box("当前没有有效输入。请先在上方选择 CK+ 示例、上传图片或拍照。")
    else:
        preview_column, meta_column = st.columns([1.55, 1])
        with preview_column:
            st.image(
                image,
                caption="当前待分析图像",
                alt="当前待分析的人脸原始图像",
                width="stretch",
            )
        with meta_column:
            render_input_meta(meta)
            st.caption(
                "页面只负责输入校验与展示。人脸检测、对齐、HOG、SVM、"
                "强度与可靠性由核心算法模块计算。"
            )
            if st.button("清除当前图片", width="stretch"):
                _clear_image_input()
                st.rerun()

    section_title("分析控制", "处理过程会显示阶段进度")
    status = get_core_status()
    if not status.available:
        st.warning(
            f"核心算法尚未接通：{status.detail}。"
            "当前仍可预览输入，但不会生成或伪造分析结果。"
        )
    run = st.button(
        "运行图片分析",
        type="primary",
        disabled=image is None,
        width="stretch",
    )
    if run and image is not None:
        _run_analysis(image, meta)

    analysis = st.session_state.get("image_latest_analysis")
    if analysis is None:
        return

    if analysis.final_annotation is None and not analysis.final_annotation_warnings:
        try:
            annotation = build_final_annotation(analysis)
            analysis.final_annotation = annotation.image
            analysis.final_annotation_warnings = annotation.warnings
        except Exception as exc:
            analysis.final_annotation_warnings = [
                f"最终标注图生成失败：{exc}"
            ]

    section_title("完整输出", f"核心耗时 {analysis.elapsed_s or 0:.2f} 秒")
    section_title(
        "最终人脸标注图",
        "直接叠加人脸框、首选类别、置信度、分类状态和融合强度",
    )
    render_final_annotation(analysis)
    render_reliability(analysis.reliability)
    st.write("")
    render_image_metrics(analysis)
    render_classification_diagnosis(analysis)

    section_title(
        "强度融合证据",
        "随机森林结果是弱监督代理；森林分歧会降低判断可靠性",
    )
    render_intensity_breakdown(analysis)

    section_title(
        "视觉证据",
        "外部检测器提供人脸框与关键点；对齐与后续分析属于核心流水线",
    )
    render_visual_triptych(analysis)

    probability_column, quality_column = st.columns([1, 1])
    with probability_column:
        section_title("七类概率分布")
        render_probabilities(analysis.probabilities)
    with quality_column:
        section_title("图像质量与输入条件")
        render_quality(analysis.quality)

    info_note(
        "结果解释：类别与置信度是模型输出；表情强度是弱监督代理值；"
        "判断可靠性反映当前图像与关键点是否足以支持结论。"
        "本页面不据此判断真实情绪或心理状态。"
    )
    section_title("导出本次结果")
    render_image_export(analysis, key="image_page")
