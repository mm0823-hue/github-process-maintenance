"""Inline Streamlit CCv2 camera recorder and payload validation helpers."""

from __future__ import annotations

import base64
import binascii
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import streamlit as st

MAX_RECORDING_SECONDS = 60
MAX_RECORDING_BYTES = 80 * 1024 * 1024


HTML = """
<section class="recorder">
  <div class="video-shell">
    <video id="live" autoplay muted playsinline></video>
    <video id="recorded" controls playsinline hidden></video>
    <div id="placeholder" class="placeholder">允许摄像头权限后开始录制</div>
  </div>
  <div class="toolbar">
    <button id="start" class="primary" type="button">开始录制</button>
    <button id="stop" class="secondary" type="button" disabled>停止录制</button>
    <span id="timer" class="timer">00:00 / 01:00</span>
  </div>
  <div id="status" class="status" role="status" aria-live="polite">
    等待开始。录制只保留在当前浏览器和 Python 会话中。
  </div>
  <div id="meta" class="meta"></div>
</section>
"""

CSS = """
:host {
  color: var(--st-text-color);
  font-family: var(--st-font);
}
.recorder {
  border: 1px solid var(--st-border-color);
  border-radius: var(--st-base-radius);
  padding: 0.8rem;
  background: var(--st-background-color);
}
.video-shell {
  position: relative;
  overflow: hidden;
  min-height: 260px;
  border-radius: calc(var(--st-base-radius) * 0.8);
  background: #111827;
}
video {
  display: block;
  width: 100%;
  max-height: 360px;
  object-fit: contain;
  background: #111827;
}
.placeholder {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  color: rgba(255, 255, 255, 0.72);
  font-size: 0.9rem;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
  margin-top: 0.75rem;
}
button {
  border-radius: var(--st-base-radius);
  border: 1px solid var(--st-border-color);
  padding: 0.55rem 0.9rem;
  font: inherit;
  font-weight: 600;
  cursor: pointer;
}
button:disabled {
  cursor: not-allowed;
  opacity: 0.45;
}
button.primary {
  color: white;
  border-color: var(--st-primary-color);
  background: var(--st-primary-color);
}
button.secondary {
  color: var(--st-text-color);
  background: var(--st-secondary-background-color);
}
.timer {
  margin-left: auto;
  font-variant-numeric: tabular-nums;
  color: var(--st-text-color);
  opacity: 0.78;
}
.status,
.meta {
  margin-top: 0.65rem;
  font-size: 0.82rem;
  line-height: 1.55;
  color: var(--st-text-color);
  opacity: 0.8;
}
"""

JS = """
const recorderInstances = new WeakMap()

export default function(component) {
  const { parentElement, data, setTriggerValue } = component
  const maxSeconds = Number(data?.maxSeconds ?? 60)
  const maxBytes = Number(data?.maxBytes ?? 83886080)

  const existing = recorderInstances.get(parentElement)
  if (existing) {
    existing.maxSeconds = maxSeconds
    existing.maxBytes = maxBytes
    return existing.cleanup
  }

  const live = parentElement.querySelector("#live")
  const recorded = parentElement.querySelector("#recorded")
  const placeholder = parentElement.querySelector("#placeholder")
  const startButton = parentElement.querySelector("#start")
  const stopButton = parentElement.querySelector("#stop")
  const timer = parentElement.querySelector("#timer")
  const status = parentElement.querySelector("#status")
  const meta = parentElement.querySelector("#meta")
  if (!live || !recorded || !startButton || !stopButton || !timer || !status) {
    return
  }

  let stream = null
  let recorder = null
  let chunks = []
  let timerId = null
  let startedAt = 0
  let objectUrl = null
  let isStopping = false
  let audioFallback = false
  let discardOnCleanup = false

  const formatSeconds = (value) => {
    const safe = Math.max(0, Math.floor(value))
    const minutes = String(Math.floor(safe / 60)).padStart(2, "0")
    const seconds = String(safe % 60).padStart(2, "0")
    return `${minutes}:${seconds}`
  }

  const setStatus = (message) => {
    status.textContent = message
  }

  const releaseTracks = () => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop())
      stream = null
    }
    live.srcObject = null
  }

  const stopTimer = () => {
    if (timerId !== null) {
      window.clearInterval(timerId)
      timerId = null
    }
  }

  const emitError = (code, message) => {
    setStatus(message)
    startButton.disabled = false
    stopButton.disabled = true
    setTriggerValue("error", { code, message })
  }

  const blobToBase64 = (blob) => new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(reader.error || new Error("读取录制数据失败"))
    reader.onloadend = () => {
      const result = String(reader.result || "")
      const comma = result.indexOf(",")
      resolve(comma >= 0 ? result.slice(comma + 1) : result)
    }
    reader.readAsDataURL(blob)
  })

  const requestStream = async () => {
    const videoConstraints = {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
    }
    try {
      const fullStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: true,
      })
      audioFallback = fullStream.getAudioTracks().length === 0
      return fullStream
    } catch (firstError) {
      setStatus("麦克风不可用，正在尝试仅视频录制")
      try {
        const videoStream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        })
        audioFallback = true
        return videoStream
      } catch (secondError) {
        const error = secondError || firstError
        if (error?.name === "NotAllowedError" || error?.name === "SecurityError") {
          throw Object.assign(new Error("摄像头或麦克风权限被拒绝"), {
            code: "permission_denied",
          })
        }
        if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
          throw Object.assign(new Error("未找到可用摄像头"), {
            code: "camera_not_found",
          })
        }
        throw Object.assign(new Error(`无法打开摄像头：${error?.message || "未知错误"}`), {
          code: "camera_error",
        })
      }
    }
  }

  const chooseMimeType = () => {
    if (!window.MediaRecorder) return ""
    const candidates = [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm",
      "video/mp4",
    ]
    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || ""
  }

  const finishRecording = async () => {
    const durationSeconds = Math.min(
      maxSeconds,
      Math.max(0, (Date.now() - startedAt) / 1000),
    )
    stopTimer()
    releaseTracks()
    const mimeType = recorder?.mimeType || chooseMimeType() || "video/webm"
    const blob = new Blob(chunks, { type: mimeType })
    chunks = []
    recorder = null
    isStopping = false
    if (!blob.size) {
      emitError("empty_recording", "录制结果为空，请重新录制")
      return
    }
    if (blob.size > maxBytes) {
      emitError(
        "too_large",
        `录制文件为 ${(blob.size / 1024 / 1024).toFixed(1)} MB，超过 ${(maxBytes / 1024 / 1024).toFixed(0)} MB 限制`,
      )
      return
    }

    if (objectUrl) URL.revokeObjectURL(objectUrl)
    objectUrl = URL.createObjectURL(blob)
    recorded.src = objectUrl
    recorded.hidden = false
    live.hidden = true
    placeholder.hidden = true
    timer.textContent = `${formatSeconds(durationSeconds)} / ${formatSeconds(maxSeconds)}`
    setStatus("录制完成，正在回传当前会话")
    if (meta) {
      meta.textContent =
        `${mimeType} · ${(blob.size / 1024 / 1024).toFixed(1)} MB · ` +
        `${audioFallback ? "仅视频（音频不可用）" : "视频与麦克风"}`
    }

    try {
      const base64 = await blobToBase64(blob)
      setTriggerValue("recorded", {
        base64,
        mimeType,
        durationSeconds,
        sizeBytes: blob.size,
        audioAvailable: !audioFallback,
        autoStopped: durationSeconds >= maxSeconds - 0.25,
        videoWidth: live.videoWidth || null,
        videoHeight: live.videoHeight || null,
      })
      setStatus("录制已回传，可在下方播放并运行视频分析")
      startButton.disabled = false
      stopButton.disabled = true
    } catch (error) {
      emitError("encode_failed", `录制数据处理失败：${error?.message || error}`)
    }
  }

  const stopRecording = () => {
    if (!recorder || recorder.state === "inactive" || isStopping) return
    isStopping = true
    stopButton.disabled = true
    setStatus("正在结束录制")
    try {
      if (typeof recorder.requestData === "function") {
        recorder.requestData()
      }
      recorder.stop()
    } catch (error) {
      isStopping = false
      emitError("stop_failed", `停止录制失败：${error?.message || error}`)
    }
  }

  const updateTimer = () => {
    const elapsed = (Date.now() - startedAt) / 1000
    const safeElapsed = Math.min(maxSeconds, elapsed)
    timer.textContent =
      `${formatSeconds(safeElapsed)} / ${formatSeconds(maxSeconds)}`
    if (elapsed >= maxSeconds) {
      setStatus("已达到 60 秒上限，正在自动停止")
      stopRecording()
    }
  }

  const startRecording = async () => {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      emitError(
        "unsupported",
        "当前浏览器不支持摄像头录制。请使用较新的 Chrome、Edge 或 Firefox，并通过 localhost 打开页面。",
      )
      return
    }

    startButton.disabled = true
    stopButton.disabled = true
    discardOnCleanup = false
    recorded.hidden = true
    live.hidden = false
    placeholder.hidden = false
    placeholder.textContent = "正在请求摄像头和麦克风权限"
    setStatus("正在请求摄像头和麦克风权限")
    chunks = []
    audioFallback = false
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl)
      objectUrl = null
    }
    if (meta) meta.textContent = ""

    try {
      stream = await requestStream()
      live.srcObject = stream
      await live.play()
      placeholder.hidden = true
      recorder = new MediaRecorder(stream)
      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) chunks.push(event.data)
      }
      recorder.onerror = (event) => {
        emitError("recorder_error", `录制失败：${event?.error?.message || "未知错误"}`)
      }
      recorder.onstop = () => {
        if (discardOnCleanup) {
          chunks = []
          releaseTracks()
          return
        }
        finishRecording().catch((error) => {
          emitError("encode_failed", `录制结果处理失败：${error?.message || error}`)
        })
      }
      startedAt = Date.now()
      recorder.start(1000)
      startButton.disabled = true
      stopButton.disabled = false
      timer.textContent = `00:00 / ${formatSeconds(maxSeconds)}`
      setStatus("正在录制。最长 60 秒，达到上限会自动停止。")
      timerId = window.setInterval(updateTimer, 250)
    } catch (error) {
      releaseTracks()
      emitError(
        error?.code || "camera_error",
        error?.message || "无法开始摄像头录制",
      )
    }
  }

  startButton.onclick = startRecording
  stopButton.onclick = stopRecording

  const cleanup = () => {
    stopTimer()
    if (recorder && recorder.state !== "inactive") {
      discardOnCleanup = true
      try {
        recorder.stop()
      } catch (_) {}
    }
    releaseTracks()
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl)
      objectUrl = null
    }
  }

  const instance = {
    maxSeconds,
    maxBytes,
    cleanup,
  }
  recorderInstances.set(parentElement, instance)
  return cleanup
}
"""


_CAMERA_COMPONENT = st.components.v2.component(
    "speech_mirror_continuous_camera_recorder",
    html=HTML,
    css=CSS,
    js=JS,
)


@dataclass(frozen=True)
class CameraRecording:
    content: bytes
    mime_type: str
    duration_seconds: float
    reported_size_bytes: Optional[int]
    audio_available: bool
    auto_stopped: bool
    video_width: Optional[int] = None
    video_height: Optional[int] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def size_bytes(self) -> int:
        return len(self.content)

    @property
    def suffix(self) -> str:
        mime = self.mime_type.lower()
        if "mp4" in mime:
            return ".mp4"
        if "webm" in mime:
            return ".webm"
        if "quicktime" in mime:
            return ".mov"
        return ".webm"

    def metadata(self) -> dict:
        return {
            "mime_type": self.mime_type,
            "duration_seconds": round(self.duration_seconds, 3),
            "size_bytes": self.size_bytes,
            "reported_size_bytes": self.reported_size_bytes,
            "audio_available": self.audio_available,
            "auto_stopped": self.auto_stopped,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "warnings": list(self.warnings),
        }


def decode_recording_payload(
    payload: Any,
    *,
    max_bytes: int = MAX_RECORDING_BYTES,
    max_duration_seconds: float = MAX_RECORDING_SECONDS + 5,
) -> CameraRecording:
    if not isinstance(payload, Mapping):
        raise ValueError("录制组件未返回有效数据。")
    encoded = payload.get("base64")
    if not isinstance(encoded, str) or not encoded.strip():
        raise ValueError("录制结果为空，请重新录制。")
    encoded = encoded.split(",", 1)[-1]
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("录制数据不是有效的 base64 视频。") from exc
    if not content:
        raise ValueError("录制结果为空，请重新录制。")
    if len(content) > max_bytes:
        raise ValueError(
            f"录制文件为 {len(content) / 1024 / 1024:.1f} MB，"
            f"超过 {max_bytes / 1024 / 1024:.0f} MB 限制。"
        )

    mime_type = str(payload.get("mimeType") or "").strip().lower()
    warnings = []
    if not mime_type.startswith("video/"):
        mime_type = "video/webm"
        warnings.append("组件未返回有效视频 MIME，按 WebM 处理。")
    try:
        duration_seconds = float(payload.get("durationSeconds"))
    except (TypeError, ValueError) as exc:
        raise ValueError("录制时长缺失或格式无效。") from exc
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("录制时长为空，请重新录制。")
    if duration_seconds > max_duration_seconds:
        raise ValueError(
            f"录制时长 {duration_seconds:.1f} 秒，超过允许上限。"
        )

    reported_size = payload.get("sizeBytes")
    try:
        reported_size = int(reported_size) if reported_size is not None else None
    except (TypeError, ValueError):
        reported_size = None
    if reported_size is not None and reported_size != len(content):
        warnings.append(
            f"组件报告大小 {reported_size} 字节，解码后为 {len(content)} 字节。"
        )

    def optional_int(name: str) -> Optional[int]:
        value = payload.get(name)
        if value is None:
            return None
        try:
            number = int(value)
            return number if number > 0 else None
        except (TypeError, ValueError):
            return None

    return CameraRecording(
        content=content,
        mime_type=mime_type,
        duration_seconds=duration_seconds,
        reported_size_bytes=reported_size,
        audio_available=bool(payload.get("audioAvailable", False)),
        auto_stopped=bool(payload.get("autoStopped", False)),
        video_width=optional_int("videoWidth"),
        video_height=optional_int("videoHeight"),
        warnings=tuple(warnings),
    )


def render_camera_recorder(
    *,
    key: str,
    max_seconds: int = MAX_RECORDING_SECONDS,
    max_bytes: int = MAX_RECORDING_BYTES,
):
    return _CAMERA_COMPONENT(
        key=key,
        data={
            "maxSeconds": int(max_seconds),
            "maxBytes": int(max_bytes),
        },
        on_recorded_change=lambda: None,
        on_error_change=lambda: None,
        width="stretch",
        height=500,
    )
