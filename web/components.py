"""Reusable presentation components."""

from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd
import streamlit as st

from web.contracts import ImageAnalysis, Reliability, TemporalAnalysis
from web.data import format_number, image_export_zip, result_json_bytes


CLASS_NAMES = {
    "anger": "愤怒",
    "angry": "愤怒",
    "contempt": "轻蔑",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "快乐",
    "happiness": "快乐",
    "sad": "悲伤",
    "sadness": "悲伤",
    "surprise": "惊讶",
    "neutral": "中性",
    "uncertain": "不确定",
}

QUALITY_NAMES = {
    "brightness": "平均亮度",
    "mean_brightness": "平均亮度",
    "contrast": "灰度对比度",
    "laplacian_var": "Laplacian 方差",
    "blur_score": "清晰度分数",
    "overexposed_ratio": "过曝像素比例",
    "underexposed_ratio": "欠曝像素比例",
    "face_ratio": "人脸画面占比",
    "roll_deg": "头部滚转角",
    "yaw_deg": "头部偏航角",
    "quality_level": "质量等级",
    "fft_high_frequency_ratio": "FFT 高频能量比例",
}

SUMMARY_NAMES = {
    "duration_s": "分析时长（秒）",
    "processed_frames": "有效分析帧",
    "total_frames": "输入帧数",
    "reliable_frame_ratio": "可靠帧比例",
    "mean_intensity": "平均表达强度",
    "active_ratio": "表达活跃比例",
    "low_expression_ratio": "低表达比例",
    "variability": "表达变化波动",
    "peak_intensity": "峰值强度",
    "event_count": "问题片段数",
    "recovery_time_s": "平均恢复时间（秒）",
    "baseline_seconds": "个人基线时长（秒）",
}

EVENT_NAMES = {
    "event_id": "片段",
    "start_s": "开始（秒）",
    "end_s": "结束（秒）",
    "duration_s": "持续（秒）",
    "type": "线索类型",
    "event_type": "线索类型",
    "label": "线索类型",
    "reliability": "判断可靠性",
    "severity": "提示等级",
    "evidence": "可见证据",
    "reason": "原因",
}


def page_header() -> None:
    st.markdown(
        """
        <div class="sm-hero">
          <div class="sm-kicker">Digital Image Processing · Project 01</div>
          <h1>演讲之镜</h1>
          <p>
            从单帧表情识别到个人基线与时序反馈。页面展示可核验的可见表达变化，
            不推断真实情绪或心理状态；低质量输入不会得到强结论。
          </p>
          <div class="sm-badge-row">
            <span class="sm-badge"><span class="sm-dot"></span>CK+ 示例 + 本地上传 + 摄像头</span>
            <span class="sm-badge">HOG + SVM 主算法接口</span>
            <span class="sm-badge">本地处理 · 结果可导出</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, note: str = "") -> None:
    st.markdown(
        (
            '<div class="sm-section">'
            f"<h3>{html.escape(title)}</h3>"
            f"<span>{html.escape(note)}</span>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def info_note(text: str) -> None:
    st.markdown(
        f'<div class="sm-data-note">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def missing_box(text: str) -> None:
    st.markdown(
        f'<div class="sm-missing">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        (
            '<div class="sm-card">'
            f'<div class="sm-card-label">{html.escape(label)}</div>'
            f'<div class="sm-card-value">{html.escape(value)}</div>'
            f'<div class="sm-card-note">{html.escape(note)}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _reliability_class(level: str) -> str:
    normalized = level.lower()
    if any(token in normalized for token in ("高", "high", "可靠")):
        return "good"
    if any(token in normalized for token in ("低", "low", "不可靠")):
        return "bad"
    if any(token in normalized for token in ("中", "medium", "part")):
        return "warn"
    return "neutral"


def render_reliability(reliability: Reliability) -> None:
    css_class = _reliability_class(reliability.level)
    st.markdown(
        (
            '<span class="sm-pill '
            f'{css_class}">判断可靠性：{html.escape(reliability.level)}</span>'
        ),
        unsafe_allow_html=True,
    )
    if reliability.reasons:
        for reason in reliability.reasons:
            st.caption("• " + reason)
    if reliability.level in ("未返回", "", None):
        st.caption("核心模块未返回可靠性字段；页面不据此推断质量。")


def _classification_is_uncertain(analysis: ImageAnalysis) -> bool:
    status = (analysis.classification_status or "").lower()
    return (
        "uncertain" in status
        or "不确定" in status
        or status in {"low_confidence", "低置信度"}
    )


def render_image_metrics(analysis: ImageAnalysis) -> None:
    is_uncertain = _classification_is_uncertain(analysis)
    columns = st.columns(4)
    with columns[0]:
        metric_card(
            "可见表情类别",
            CLASS_NAMES.get((analysis.label or "").lower(), analysis.label or "未返回"),
            (
                "模型首选类别；分类状态为不确定，不代表没有类别"
                if is_uncertain
                else "分类器输出；不等于主观情绪真值"
            ),
        )
    with columns[1]:
        confidence = (
            f"{analysis.confidence:.1%}"
            if analysis.confidence is not None
            else "未返回"
        )
        metric_card(
            "分类置信度",
            confidence,
            (
                "低于 40% 阈值，保留首选类别但标记为不确定"
                if is_uncertain
                else "结合判断可靠性阅读"
            ),
        )
    with columns[2]:
        intensity = (
            f"{analysis.intensity:.3f}"
            if analysis.intensity is not None
            else "未返回"
        )
        metric_card("表情强度", intensity, "0～1 弱监督估计，不是心理量表")
    with columns[3]:
        level = str(
            analysis.quality.get("quality_level", "未返回")
        )
        metric_card("图像质量", level, "暗光、模糊、侧脸会影响结论")


def render_classification_diagnosis(analysis: ImageAnalysis) -> None:
    label = CLASS_NAMES.get(
        (analysis.label or "").lower(),
        analysis.label or "未返回",
    )
    confidence = (
        f"{analysis.confidence:.1%}"
        if analysis.confidence is not None
        else "未返回"
    )
    if _classification_is_uncertain(analysis):
        st.warning(
            f"分类状态为不确定。模型首选类别是“{label}”，置信度为 {confidence}；"
            "这是七类中相对最高的一项，不是对你主观表情的确定判断。"
        )
    else:
        st.info(
            f"模型首选类别是“{label}”，置信度为 {confidence}。"
            "分类结论仍受 CK+ 与实际拍摄场景差异影响。"
        )


def render_final_annotation(analysis: ImageAnalysis) -> None:
    label = CLASS_NAMES.get(
        (analysis.label or "").lower(),
        analysis.label or "类别未返回",
    )
    if analysis.final_annotation is None:
        missing_box(
            "未生成最终人脸标注图。下方保留原始输入和核心已返回的中间结果。"
        )
    else:
        st.image(
            analysis.final_annotation,
            caption="最终人脸标注图：人脸框、首选类别、置信度与融合强度",
            alt=f"人脸最终标注图，类别为{label}",
            width="stretch",
        )
    for warning in analysis.final_annotation_warnings:
        st.warning(warning)


def render_intensity_breakdown(analysis: ImageAnalysis) -> None:
    parts = analysis.intensity_parts
    if not parts:
        missing_box("核心模块尚未返回强度分项。")
        return

    columns = st.columns(3)
    with columns[0]:
        metric_card(
            "随机森林强度",
            format_number(parts.get("model"), 5),
            "CK+ 弱监督代理模型的单帧估计",
        )
    with columns[1]:
        metric_card(
            "森林标准差",
            format_number(parts.get("forest_std"), 5),
            "树间分歧；越大表示强度估计越不稳定",
        )
    with columns[2]:
        metric_card(
            "融合强度",
            format_number(analysis.intensity, 5),
            "概率、几何与随机森林结果的融合值",
        )

    supporting = []
    for key, label in (
        ("probability", "分类概率强度"),
        ("geometry", "关键点几何强度"),
        ("model_confidence", "森林一致度"),
    ):
        if parts.get(key) is not None:
            supporting.append(f"{label} {format_number(parts.get(key), 5)}")
    if supporting:
        st.caption(" · ".join(supporting))


def render_probabilities(probabilities: Mapping[str, float]) -> None:
    if not probabilities:
        missing_box("核心模块尚未返回七类概率分布。")
        return
    rows = []
    for key, value in probabilities.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "类别": CLASS_NAMES.get(str(key).lower(), str(key)),
                "概率": number,
            }
        )
    if not rows:
        missing_box("概率字段格式无效。")
        return
    frame = pd.DataFrame(rows).sort_values("概率", ascending=False)
    st.bar_chart(frame, x="类别", y="概率", height=280, width="stretch")
    st.dataframe(
        frame.style.format({"概率": "{:.2%}"}),
        hide_index=True,
        width="stretch",
    )


def _format_quality_value(key: str, value: Any) -> str:
    if any(token in key.lower() for token in ("ratio", "proportion")):
        try:
            return f"{float(value):.1%}"
        except (TypeError, ValueError):
            pass
    return format_number(value)


def render_quality(quality: Mapping[str, Any]) -> None:
    if not quality:
        missing_box("核心模块尚未返回图像质量指标。")
        return
    rows = []
    for key, value in quality.items():
        if key in ("reliability", "reliability_reasons"):
            continue
        rows.append(
            {
                "指标": QUALITY_NAMES.get(str(key), str(key)),
                "数值": _format_quality_value(str(key), value),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_visual_triptych(analysis: ImageAnalysis) -> None:
    columns = st.columns(3)
    panels = (
        ("人脸区域边界框", analysis.face_box),
        ("面部关键点", analysis.landmarks),
        ("对齐后人脸", analysis.aligned_face),
    )
    for column, (title, image) in zip(columns, panels):
        with column:
            st.markdown(f"**{title}**")
            if image is None:
                missing_box("该中间结果未返回。")
            else:
                st.image(
                    image,
                    alt=f"{title}的中间分析结果",
                    width="stretch",
                )


def _flatten_series(series: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in series:
        row = dict(item)
        try:
            row["time_s"] = float(row.get("time_s", 0.0))
        except (TypeError, ValueError):
            continue
        rows.append(row)
    return pd.DataFrame(rows)


def render_timeline(analysis: TemporalAnalysis) -> None:
    frame = _flatten_series(analysis.series)
    if frame.empty:
        missing_box("核心模块尚未返回逐采样点的时间序列。")
        return
    intensity_column = next(
        (
            column
            for column in ("intensity", "expression_intensity", "smoothed_intensity")
            if column in frame.columns
        ),
        None,
    )
    if intensity_column is None:
        missing_box("时间序列缺少 intensity 字段。")
        return
    frame["intensity"] = pd.to_numeric(frame[intensity_column], errors="coerce")
    st.line_chart(
        frame.dropna(subset=["intensity"]),
        x="time_s",
        y="intensity",
        height=330,
        width="stretch",
    )
    st.caption(
        "横轴为视频时间，纵轴为可见表情强度代理值。曲线用于观察变化，"
        "不代表心理状态测量。"
    )


def render_baseline(baseline: Mapping[str, Any]) -> None:
    if not baseline:
        missing_box("个人基线尚未返回。完整视频分析需要明确标注或自动采集基线窗口。")
        return
    rows = []
    for key, value in baseline.items():
        rows.append(
            {
                "参数": key,
                "数值": format_number(value),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_events(events: List[Dict[str, Any]]) -> None:
    if not events:
        missing_box("未返回问题片段，或本次窗口没有触发候选事件。")
        return
    rows = []
    for index, event in enumerate(events, start=1):
        row = {}
        for key, value in event.items():
            row[EVENT_NAMES.get(str(key), str(key))] = format_number(value)
        if "片段" not in row:
            row["片段"] = index
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_summary(summary: Mapping[str, Any]) -> None:
    if not summary:
        missing_box("核心模块尚未返回训练摘要。")
        return
    columns = st.columns(3)
    for index, (key, value) in enumerate(summary.items()):
        with columns[index % 3]:
            metric_card(
                SUMMARY_NAMES.get(str(key), str(key)),
                format_number(value),
            )


def render_image_export(analysis: ImageAnalysis, key: str) -> None:
    columns = st.columns(2)
    with columns[0]:
        st.download_button(
            "导出结果 JSON",
            result_json_bytes(analysis),
            file_name="speech_mirror_image.json",
            mime="application/json",
            width="stretch",
            key=f"{key}_json",
        )
    with columns[1]:
        st.download_button(
            "导出结果与可视化 ZIP",
            image_export_zip(analysis, "speech_mirror_image"),
            file_name="speech_mirror_image.zip",
            mime="application/zip",
            width="stretch",
            key=f"{key}_zip",
        )


def render_temporal_export(analysis: TemporalAnalysis, key: str) -> None:
    st.download_button(
        "导出时间轴与摘要 JSON",
        result_json_bytes(analysis),
        file_name="speech_mirror_training.json",
        mime="application/json",
        width="stretch",
        key=f"{key}_json",
    )


def render_input_meta(meta: Mapping[str, Any]) -> None:
    visible = {key: value for key, value in meta.items() if value not in (None, "")}
    if not visible:
        return
    st.caption("输入信息 · " + " · ".join(f"{key}: {value}" for key, value in visible.items()))
