from __future__ import annotations

import base64
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _payload(content: bytes = b"test-video") -> dict:
    return {
        "base64": base64.b64encode(content).decode("ascii"),
        "mimeType": "video/webm;codecs=vp8,opus",
        "durationSeconds": 2.5,
        "sizeBytes": len(content),
        "audioAvailable": False,
        "autoStopped": False,
        "videoWidth": 1280,
        "videoHeight": 720,
    }


def test_speech_page_camera_mode_degrades_without_recording():
    # Run AppTest before importing camera_recorder in this process. CCv2
    # registration belongs to the Streamlit script runtime; a pre-imported
    # module would otherwise be reused without registering in AppTest.
    app = AppTest.from_file(
        str(PROJECT_ROOT / "app.py"),
        default_timeout=120,
    ).run()
    app.radio(key="speech_mode").set_value("连续摄像头练习").run()
    assert not app.exception
    text = "\n".join(
        [element.value for element in app.markdown]
        + [element.value for element in app.caption]
    )
    assert "尚未得到录制视频" in text


def test_decode_recording_payload_metadata():
    from web.camera_recorder import decode_recording_payload

    recording = decode_recording_payload(_payload())
    assert recording.content == b"test-video"
    assert recording.suffix == ".webm"
    assert recording.duration_seconds == 2.5
    assert recording.audio_available is False
    assert recording.metadata()["video_width"] == 1280


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "录制结果为空"),
        (
            {
                **_payload(),
                "durationSeconds": 61,
            },
            "超过允许上限",
        ),
        (
            {
                **_payload(),
                "base64": "",
            },
            "录制结果为空",
        ),
    ],
)
def test_decode_recording_payload_rejects_invalid_input(payload, message):
    from web.camera_recorder import decode_recording_payload

    with pytest.raises(ValueError, match=message):
        decode_recording_payload(payload, max_duration_seconds=60)


def test_camera_component_uses_ccv2_events_only():
    from web.camera_recorder import JS

    assert "setTriggerValue" in JS
    assert "window.Streamlit" not in JS
    assert "postMessage" not in JS
    assert "setComponentValue" not in JS


def test_recorded_camera_session_reuses_video_pipeline(tmp_path):
    import cv2
    from web.camera_recorder import CameraRecording
    from web.data import load_ckplus_frame

    image, _ = load_ckplus_frame("S005", "001", "last")
    video_path = tmp_path / "recorded.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        2.0,
        (image.shape[1], image.shape[0]),
    )
    assert writer.isOpened()
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for _ in range(4):
        writer.write(frame)
    writer.release()
    content = video_path.read_bytes()

    app = AppTest.from_file(
        str(PROJECT_ROOT / "app.py"),
        default_timeout=180,
    ).run()
    app.radio(key="speech_mode").set_value("连续摄像头练习").run()
    app.session_state["speech_camera_recording"] = CameraRecording(
        content=content,
        mime_type="video/mp4",
        duration_seconds=2.0,
        reported_size_bytes=len(content),
        audio_available=False,
        auto_stopped=False,
        video_width=image.shape[1],
        video_height=image.shape[0],
    )
    app.run()
    app.button(key="run_recorded_camera_video").click().run()
    assert not app.exception
    assert "speech_camera_result" in app.session_state
