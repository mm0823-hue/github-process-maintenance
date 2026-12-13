"""Uploaded-video and still-camera speech training page."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from web.camera_recorder import (
    MAX_RECORDING_BYTES,
    MAX_RECORDING_SECONDS,
    CameraRecording,
    decode_recording_payload,
    render_camera_recorder,
)
from web.components import (
    info_note,
    missing_box,
    render_baseline,
    render_events,
    render_reliability,
    render_summary,
    render_temporal_export,
    render_timeline,
    section_title,
)
from web.contracts import ContractError
from web.core_adapter import (
    CoreCallError,
    CoreUnavailable,
    analyze_video,
    get_core_status,
)


VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]


def _analyze_video_bytes(
    content: bytes,
    suffix: str,
    sample_fps: float,
    progress_callback: Any,
):
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix or ".webm",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temp_path = Path(temporary.name)
        return analyze_video(
            temp_path,
            sample_fps=sample_fps,
            progress_callback=progress_callback,
        )
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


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
        help=(
            "建议正脸、人脸在画面中占据较大比例、光线稳定、"
            "时长 20 秒以上，并包含可识别的个人基线区间。"
        ),
    )
    if uploaded is None:
        missing_box(
            "尚未选择视频。上传后可先播放预览，再由核心模块抽帧处理。"
            "拍摄时请让人脸在画面中占据较大比例；太远的全身构图可能降低检测稳定性。"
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

    try:
        analysis = _analyze_video_bytes(
            content,
            Path(uploaded.name).suffix or ".mp4",
            sample_fps,
            on_progress,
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
    progress.progress(1.0, text="视频分析完成")
    st.session_state["speech_video_result"] = analysis

    st.write("")
    _render_temporal_result(analysis)


def _render_camera_mode() -> None:
    info_note(
        "连续摄像头练习会请求当前浏览器的摄像头和麦克风，录成一段最长 60 秒的视频，"
        "再复用现有视频分析链路生成个人基线、强度曲线、问题片段和时间轴。"
        "它不等同于“上传视频”别名，也不是单张拍照。"
        "录制时请靠近镜头并让人脸占据较大画面比例。"
    )
    st.caption(
        "推荐使用最新版 Chrome、Edge 或 Firefox，并通过 localhost 打开。"
        "录制原片不会写入项目目录；分析时只创建临时文件，并在 finally 中删除。"
    )

    reset_token = int(st.session_state.get("speech_camera_recorder_reset", 0))
    recording = st.session_state.get("speech_camera_recording")
    if not isinstance(recording, CameraRecording):
        component_key = f"speech_camera_recorder_{reset_token}"
        recorder_result = render_camera_recorder(
            key=component_key,
            max_seconds=MAX_RECORDING_SECONDS,
            max_bytes=MAX_RECORDING_BYTES,
        )

        error_payload = getattr(recorder_result, "error", None)
        if error_payload:
            if isinstance(error_payload, dict):
                message = str(error_payload.get("message") or "摄像头录制失败")
            else:
                message = str(error_payload)
            st.session_state["speech_camera_recorder_error"] = message
            st.error(message)

        recorded_payload = getattr(recorder_result, "recorded", None)
        if recorded_payload:
            try:
                recording = decode_recording_payload(
                    recorded_payload,
                    max_bytes=MAX_RECORDING_BYTES,
                )
            except ValueError as exc:
                st.session_state["speech_camera_recorder_error"] = str(exc)
                st.error(str(exc))
            else:
                recording_id = hashlib.sha1(recording.content).hexdigest()
                previous = st.session_state.get("speech_camera_recording")
                previous_id = (
                    hashlib.sha1(previous.content).hexdigest()
                    if isinstance(previous, CameraRecording)
                    else None
                )
                if previous_id != recording_id:
                    st.session_state.pop("speech_camera_result", None)
                st.session_state["speech_camera_recording"] = recording
                st.session_state["speech_camera_recording_id"] = recording_id
                st.session_state.pop("speech_camera_recorder_error", None)

    recording = st.session_state.get("speech_camera_recording")
    stored_error = st.session_state.get("speech_camera_recorder_error")
    if stored_error:
        st.error(str(stored_error))

    if not isinstance(recording, CameraRecording):
        missing_box(
            "尚未得到录制视频。允许浏览器权限后点击“开始录制”，停止后视频会在此预览。"
        )
        return

    section_title("录制视频回放", "确认画面与声音后再进入视频分析")
    st.video(
        recording.content,
        alt="连续摄像头练习录制视频回放",
    )
    st.table(
        {
            "MIME": recording.mime_type,
            "时长": f"{recording.duration_seconds:.2f} 秒",
            "大小": f"{recording.size_bytes / 1024 / 1024:.2f} MB",
            "音频": "可用" if recording.audio_available else "不可用（仅视频）",
            "停止方式": "达到 60 秒自动停止" if recording.auto_stopped else "手动停止",
        }
    )
    if not recording.audio_available:
        st.warning("麦克风不可用，已使用仅视频录制。时序分析不依赖音频。")
    if recording.auto_stopped:
        st.info("录制已达到 60 秒上限并自动停止。")
    for warning in recording.warnings:
        st.warning(warning)

    sample_fps = st.slider(
        "摄像头视频抽帧频率（FPS）",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.5,
        key="camera_video_sample_fps",
        help="降低抽帧频率可减少处理时间；当前视频仍是完整录制结果。",
    )
    status = get_core_status()
    if not status.available:
        st.warning(
            f"核心算法尚未接通：{status.detail}。录制视频仍可预览，但无法生成时序结果。"
        )

    action_column, reset_column = st.columns(2)
    with action_column:
        analyze_clicked = st.button(
            "分析录制视频",
            type="primary",
            width="stretch",
            key="run_recorded_camera_video",
        )
    with reset_column:
        reset_clicked = st.button(
            "重新录制",
            width="stretch",
            key="reset_recorded_camera_video",
        )
    if reset_clicked:
        for key in (
            "speech_camera_recording",
            "speech_camera_recording_id",
            "speech_camera_result",
            "speech_camera_recorder_error",
        ):
            st.session_state.pop(key, None)
        st.session_state["speech_camera_recorder_reset"] = reset_token + 1
        st.rerun()

    if analyze_clicked:
        progress = st.progress(0.0, text="准备分析录制视频")
        status_line = st.empty()

        def on_progress(value: float, message: str) -> None:
            progress.progress(
                min(max(float(value), 0.0), 1.0),
                text=message,
            )
            status_line.caption(message)

        try:
            analysis = _analyze_video_bytes(
                recording.content,
                recording.suffix,
                sample_fps,
                on_progress,
            )
        except (
            CoreUnavailable,
            CoreCallError,
            ContractError,
            ValueError,
            OSError,
        ) as exc:
            progress.empty()
            status_line.empty()
            st.error(str(exc))
        except Exception as exc:
            progress.empty()
            status_line.empty()
            st.error(f"录制视频分析出现未预期错误：{exc}")
        else:
            progress.progress(1.0, text="录制视频分析完成")
            st.session_state["speech_camera_result"] = analysis

    analysis = st.session_state.get("speech_camera_result")
    if analysis is not None:
        st.write("")
        _render_temporal_result(analysis)


def render() -> None:
    section_title("演讲训练输入", "本地上传视频 / 连续摄像头练习")
    mode = st.radio(
        "输入模式",
        ["上传视频分析", "连续摄像头练习"],
        horizontal=True,
        key="speech_mode",
        label_visibility="collapsed",
    )
    if mode == "上传视频分析":
        _render_video_mode()
    else:
        _render_camera_mode()
