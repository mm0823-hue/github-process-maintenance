"""Uploaded-video and still-camera speech training page."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import streamlit as st

from web.components import (
    info_note,
    missing_box,
    render_baseline,
    render_events,
    render_image_metrics,
    render_reliability,
    render_summary,
    render_temporal_export,
    render_timeline,
    render_visual_triptych,
    section_title,
)
from web.contracts import ContractError
from web.core_adapter import (
    CoreCallError,
    CoreUnavailable,
    analyze_image,
    analyze_video,
    get_core_status,
)
from web.data import decode_image_bytes


VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]


def _video_progress(on_progress: Any) -> None:
    st.caption("视频将按核心模块的抽帧策略处理；长视频需要等待。")


def _render_temporal_result(payload: Any) -> None:
    section_title("判断可靠性与个人基线", "低可靠片段不应被解释为表达结论")
    render_reliability(payload.reliability)
    st.write("")
    baseline_column, summary_column = st.columns([1, 1])
    with baseline_column:
        st.markdown("**个人基线参数**")
        render_baseline(payload.baseline)
    with summary_column:
        st.markdown("**可靠性证据**")
        if payload.reliability.reasons:
            for reason in payload.reliability.reasons:
                st.caption("• " + reason)
        else:
            missing_box("核心模块未提供可靠性原因。")
        if payload.meta:
            st.caption(
                "处理信息 · "
                + " · ".join(f"{key}: {value}" for key, value in payload.meta.items())
            )

    section_title("可见表达强度曲线", "横轴为时间；不以单一数值代表整个演讲")
    render_timeline(payload)

    section_title("问题片段与时间轴", "候选可见表达线索")
    render_events(payload.events)

    section_title("训练摘要")
    render_summary(payload.summary)

    section_title("导出训练结果")
    render_temporal_export(payload, key="speech_page")


def _render_video_mode() -> None:
    uploaded = st.file_uploader(
        "上传本地演讲视频",
        type=VIDEO_TYPES,
        key="speech_video_upload",
        help="建议正脸、光线稳定、时长 20 秒以上，并包含可识别的个人基线区间。",
    )
    if uploaded is None:
        missing_box(
            "尚未选择视频。上传后可先播放预览，再由核心模块抽帧处理。"
            "视频分析页才具备个人基线、强度曲线、问题片段和时间轴输出。"
        )
        return

    content = uploaded.getvalue()
    size_mb = len(content) / 1024 / 1024
    st.video(content)
    st.caption(f"输入预览 · {uploaded.name} · {size_mb:.1f} MB")
    if size_mb > 200:
        st.warning("视频较大，浏览器上传和抽帧处理可能较慢。演示时建议使用 1～3 分钟素材。")

    sample_fps = st.slider(
        "抽帧频率（FPS）",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.5,
        help="降低抽帧频率可减少处理时间；具体实现由核心模块决定。",
    )
    status = get_core_status()
    if not status.available:
        st.warning(
            f"核心算法尚未接通：{status.detail}。当前只展示输入预览，不生成时序结果。"
        )

    if not st.button(
        "运行视频分析",
        type="primary",
        width="stretch",
        key="run_video",
    ):
        return

    progress = st.progress(0.0, text="准备视频分析")
    status_line = st.empty()

    def on_progress(value: float, message: str) -> None:
        progress.progress(
            min(max(float(value), 0.0), 1.0),
            text=message,
        )
        status_line.caption(message)

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=Path(uploaded.name).suffix or ".mp4",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temp_path = Path(temporary.name)
        analysis = analyze_video(
            temp_path,
            sample_fps=sample_fps,
            progress_callback=on_progress,
        )
    except (CoreUnavailable, CoreCallError, ContractError, ValueError, OSError) as exc:
        progress.empty()
        status_line.empty()
        st.error(str(exc))
        with st.expander("核心接口约定"):
            st.code(
                "src.app_service.analyze_video(\n"
                "    video_path, progress_callback=None, sample_fps=2.0\n"
                ") -> dict",
                language="python",
            )
        return
    except Exception as exc:
        progress.empty()
        status_line.empty()
        st.error(f"视频分析出现未预期错误：{exc}")
        return
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass

    progress.progress(1.0, text="视频分析完成")
    st.session_state["speech_video_result"] = analysis

    st.write("")
    _render_temporal_result(analysis)


def _render_camera_mode() -> None:
    info_note(
        "摄像头拍照是 P0 单帧检查：显示当前可见表情、概率、强度、质量和可靠性。"
        "个人基线、强度曲线与时间轴需要可追溯的视频序列；页面不会用单张照片伪造时序结论。"
    )
    captured = st.camera_input(
        "采集当前画面",
        key="speech_camera",
        help="允许浏览器访问摄像头后拍照；图像只在本地应用中处理。",
    )
    if captured is None:
        missing_box("尚未采集画面。拍照后可进行单帧快速检查。")
        return

    try:
        image = decode_image_bytes(captured.getvalue())
    except Exception as exc:
        st.error(f"摄像头照片无法解码：{exc}")
        return
    st.image(image, caption="摄像头输入预览", width="stretch")

    status = get_core_status()
    if not status.available:
        st.warning(
            f"核心算法尚未接通：{status.detail}。当前只展示摄像头预览。"
        )

    if not st.button(
        "分析当前画面",
        type="primary",
        width="stretch",
        key="run_camera_frame",
    ):
        return

    progress = st.progress(0.0, text="准备单帧检查")

    def on_progress(value: float, message: str) -> None:
        progress.progress(
            min(max(float(value), 0.0), 1.0),
            text=message,
        )

    try:
        analysis = analyze_image(
            image,
            context={
                "schema_version": 1,
                "input_source": "camera_photo",
                "temporal": False,
            },
            progress_callback=on_progress,
        )
    except (CoreUnavailable, CoreCallError, ContractError, ValueError) as exc:
        progress.empty()
        st.error(str(exc))
        return
    except Exception as exc:
        progress.empty()
        st.error(f"摄像头单帧分析出现未预期错误：{exc}")
        return

    progress.progress(1.0, text="单帧检查完成")
    st.session_state["speech_camera_result"] = analysis

    section_title("当前画面输出")
    render_reliability(analysis.reliability)
    st.write("")
    render_image_metrics(analysis)
    render_visual_triptych(analysis)

    section_title("当前时序能力说明")
    baseline_column, timeline_column = st.columns(2)
    with baseline_column:
        missing_box("单张照片不足以建立连续个人基线。")
    with timeline_column:
        missing_box("单张照片不生成强度曲线或问题片段时间轴。")

    info_note(
        "若要查看个人基线、完整强度曲线、问题片段和训练摘要，请在“上传视频分析”中"
        "输入一段连续演讲视频。连续摄像头流属于 P1，在 P0 全部稳定后再启用。"
    )


def render() -> None:
    section_title("演讲训练输入", "本地上传视频 / 本地摄像头拍照")
    mode = st.radio(
        "输入模式",
        ["上传视频分析", "摄像头单张检查"],
        horizontal=True,
        key="speech_mode",
        label_visibility="collapsed",
    )
    if mode == "上传视频分析":
        _render_video_mode()
    else:
        _render_camera_mode()
