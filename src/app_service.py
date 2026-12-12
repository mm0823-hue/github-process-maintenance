"""Stable web-facing service for local classical image analysis."""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np

from .classifier import DEFAULT_MODEL_PATH, ExpressionClassifier
from .face_pipeline import DlibFacePipeline, draw_face_box, draw_landmarks
from .features import extract_feature_vector
from .intensity import (
    DEFAULT_INTENSITY_MODEL_PATH,
    IntensityRegressor,
    fuse_intensity,
    geometric_intensity,
    probability_intensity,
)
from .io_utils import ensure_rgb_uint8
from .preprocess import align_face_by_eyes
from .quality import assess_quality
from .reliability import assess_reliability
from .temporal import (
    detect_events,
    robust_baseline,
    summarize_series,
)

ProgressCallback = Callable[[float, str], None]


@lru_cache(maxsize=1)
def _face_pipeline() -> DlibFacePipeline:
    return DlibFacePipeline()


@lru_cache(maxsize=4)
def _classifier(model_path: str) -> ExpressionClassifier:
    return ExpressionClassifier(Path(model_path))


@lru_cache(maxsize=4)
def _intensity_model(model_path: str) -> IntensityRegressor:
    return IntensityRegressor(Path(model_path))


def _report(
    callback: Optional[ProgressCallback],
    fraction: float,
    message: str,
) -> None:
    if callback is not None:
        callback(float(fraction), message)


def service_info() -> dict:
    try:
        face = _face_pipeline()
        detector = "dlib HOG+SVM"
        predictor = (
            "dlib 68-point regression-tree predictor"
            if face.predictor is not None
            else "unavailable"
        )
    except Exception as exc:
        detector = f"unavailable: {exc}"
        predictor = "unavailable"
    model_path = Path(DEFAULT_MODEL_PATH)
    intensity_path = Path(DEFAULT_INTENSITY_MODEL_PATH)
    return {
        "service": "Speech Mirror classical core",
        "python_requires": "3.10",
        "face_detector": detector,
        "landmark_predictor": predictor,
        "expression_model": (
            str(model_path) if model_path.is_file() else "not_trained"
        ),
        "intensity_model": (
            str(intensity_path) if intensity_path.is_file() else "not_trained"
        ),
        "intensity_target": "weak sequence-position proxy; not ground-truth intensity",
        "uses_deep_learning": False,
        "uses_remote_api": False,
    }


def analyze_image(
    image_rgb: np.ndarray,
    context: Optional[Mapping[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> dict:
    """Analyze one RGB image and return the web core contract payload."""
    started = time.perf_counter()
    context = dict(context or {})
    image = ensure_rgb_uint8(image_rgb)
    _report(progress_callback, 0.10, "检查灰度、曝光与清晰度")
    initial_quality = assess_quality(image)

    _report(progress_callback, 0.30, "检测人脸并提取 68 点关键点")
    face = None
    face_error = None
    supplied_landmarks = context.get("ckplus_landmarks")
    use_supplied = bool(context.get("use_supplied_landmarks", False))
    try:
        face = _face_pipeline().analyze(
            image,
            ground_truth_landmarks=(
                np.asarray(supplied_landmarks, dtype=np.float32)
                if use_supplied and supplied_landmarks is not None
                else None
            ),
        )
    except Exception as exc:
        face_error = str(exc)

    face_box = face.box if face is not None else None
    quality = assess_quality(image, face_box)
    roll_deg = face.roll_deg if face is not None else None
    if roll_deg is not None:
        quality["roll_deg"] = round(float(roll_deg), 4)
    else:
        quality["roll_deg"] = None

    aligned_face = None
    matrix = None
    interpolation = None
    alignment_method = None
    alignment_fallback_reason = None
    alignment_error = None
    if face is not None:
        _report(progress_callback, 0.52, "按双眼位置进行仿射对齐")
        try:
            alignment = align_face_by_eyes(
                image,
                face.landmarks,
                face.box,
                output_size=160,
            )
            aligned_face = alignment.image
            matrix = alignment.matrix.tolist()
            interpolation = alignment.interpolation
            alignment_method = alignment.method
            alignment_fallback_reason = alignment.fallback_reason
        except Exception as exc:
            alignment_error = str(exc)

    model_path = context.get("model_path") or str(DEFAULT_MODEL_PATH)
    classifier = _classifier(str(model_path))
    intensity_model_path = (
        context.get("intensity_model_path")
        or str(DEFAULT_INTENSITY_MODEL_PATH)
    )
    intensity_model = _intensity_model(str(intensity_model_path))
    prediction = None
    classifier_feature_bundle = None
    intensity_feature_bundle = None
    intensity_model_result = None
    model_error = None
    if (
        classifier.available
        and face is not None
        and aligned_face is not None
    ):
        _report(progress_callback, 0.68, "提取 HOG、LBP 与几何特征并运行 SVM")
        try:
            classifier_feature_bundle = classifier.extract_feature_bundle(
                aligned_face,
                face.landmarks,
                face_box=face_bbox(face.box),
            )
        except Exception as exc:
            model_error = str(exc)
    if classifier.available and classifier_feature_bundle is not None:
        try:
            prediction = classifier.predict_features(
                classifier.prepare_feature_vector(classifier_feature_bundle)
            )
        except Exception as exc:
            model_error = str(exc)
    if (
        intensity_model.available
        and face is not None
        and aligned_face is not None
    ):
        try:
            intensity_feature_bundle = extract_feature_vector(
                aligned_face,
                face.landmarks,
                face_box=face_bbox(face.box),
            )
        except Exception as exc:
            model_error = (
                f"{model_error}; {exc}" if model_error else str(exc)
            )
    if (
        intensity_model.available
        and intensity_feature_bundle is not None
        and face is not None
    ):
        try:
            intensity_model_result = intensity_model.predict(
                intensity_feature_bundle.vector
            )
        except Exception as exc:
            model_error = (
                f"{model_error}; {exc}" if model_error else str(exc)
            )

    confidence = prediction.confidence if prediction is not None else None
    reliability = assess_reliability(
        quality,
        face_detected=face is not None,
        landmark_available=face is not None and face.landmarks is not None,
        classifier_available=classifier.available,
        confidence=confidence,
        roll_deg=roll_deg,
    )
    if model_error:
        reliability["reasons"].append(f"SVM 推理失败：{model_error}")
    if alignment_error:
        reliability["reasons"].append(f"人脸对齐失败：{alignment_error}")

    intensity = None
    intensity_parts = {}
    if prediction is not None and face is not None:
        probability_value = probability_intensity(prediction.probabilities)
        geometry_value = geometric_intensity(face.landmarks)
        model_value = (
            intensity_model_result.value
            if intensity_model_result is not None
            else None
        )
        intensity_parts = {
            "probability": probability_value,
            "geometry": geometry_value,
            "model": model_value,
            "forest_std": (
                intensity_model_result.tree_std
                if intensity_model_result is not None
                else None
            ),
            "model_confidence": (
                intensity_model_result.uncertainty
                if intensity_model_result is not None
                else None
            ),
        }
        intensity = fuse_intensity(
            probability=probability_value,
            geometry=geometry_value,
            model=model_value,
        )
        if (
            intensity_model_result is not None
            and intensity_model_result.uncertainty < 0.35
        ):
            reliability["reasons"].append(
                "随机森林对当前强度估计的分歧较大"
            )
            score = max(0.0, float(reliability.get("score", 0.0)) - 0.15)
            reliability["score"] = round(score, 4)
            reliability["level"] = (
                "高" if score >= 0.75 else "中" if score >= 0.45 else "低"
            )

    visuals = {
        "original": image,
        "face_box": (
            draw_face_box(image, face.box, face.detection_source)
            if face is not None
            else image.copy()
        ),
        "landmarks": (
            draw_landmarks(image, face.landmarks, face.box)
            if face is not None
            else image.copy()
        ),
        "aligned_face": aligned_face,
    }
    _report(progress_callback, 0.92, "汇总可靠性与接口字段")
    return {
        "visuals": visuals,
        "prediction": {
            "label": prediction.label if prediction is not None else None,
            "top_label": prediction.top_label if prediction is not None else None,
            "confidence": confidence,
            "uncertain": prediction.uncertain if prediction is not None else None,
            "classification_status": (
                prediction.classification_status
                if prediction is not None
                else None
            ),
            "classification_status_zh": (
                prediction.classification_status_zh
                if prediction is not None
                else None
            ),
            "probabilities": (
                prediction.probabilities if prediction is not None else {}
            ),
        },
        "intensity": (
            None
            if intensity is None
            else {
                "value": round(float(intensity), 6),
                "parts": intensity_parts,
                "target_type": "weak proxy",
            }
        ),
        "quality": quality,
        "reliability": reliability,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "meta": {
            "face": face.as_dict() if face is not None else None,
            "face_error": face_error,
            "classifier_status": (
                "loaded" if classifier.available else "not_trained"
            ),
            "model_path": str(model_path),
            "intensity_model_status": (
                "loaded" if intensity_model.available else "not_trained"
            ),
            "intensity_model_path": str(intensity_model_path),
            "alignment_matrix": matrix,
            "interpolation": interpolation,
            "alignment_method": alignment_method,
            "alignment_fallback_reason": alignment_fallback_reason,
            "alignment_error": alignment_error,
            "initial_quality": initial_quality,
            "external_models": {
                "face_detection": "dlib HOG+SVM",
                "landmarks": "dlib regression trees",
            },
        },
    }


def analyze_video(
    video_path: Path,
    progress_callback: Optional[ProgressCallback] = None,
    sample_fps: float = 2.0,
    context: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Sample a local video and produce a timeline of observable proxies."""
    started = time.perf_counter()
    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_fps = max(0.1, float(sample_fps))
    if source_fps <= 0:
        source_fps = 25.0
    step = max(1, int(round(source_fps / sample_fps)))
    series = []
    frame_index = 0
    sampled = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                payload = analyze_image(frame_rgb, context=context)
                intensity_payload = payload.get("intensity")
                intensity_value = (
                    float(intensity_payload["value"])
                    if isinstance(intensity_payload, Mapping)
                    and intensity_payload.get("value") is not None
                    else None
                )
                prediction = payload.get("prediction", {})
                reliability = payload.get("reliability", {})
                series.append(
                    {
                        "time_s": round(frame_index / source_fps, 4),
                        "intensity": intensity_value,
                        "confidence": prediction.get("confidence"),
                        "label": prediction.get("label"),
                        "top_label": prediction.get("top_label"),
                        "uncertain": prediction.get("uncertain"),
                        "classification_status": prediction.get(
                            "classification_status"
                        ),
                        "reliability": reliability.get("level", "低"),
                        "reasons": reliability.get("reasons", []),
                    }
                )
                sampled += 1
            frame_index += 1
            if progress_callback and frame_count > 0 and frame_index % max(step, 5) == 0:
                progress_callback(
                    min(0.95, frame_index / max(1, frame_count)),
                    f"已处理 {sampled} 个抽样帧",
                )
    finally:
        capture.release()

    baseline = robust_baseline(
        row["intensity"] for row in series if row["intensity"] is not None
    )
    events = detect_events(series, baseline)
    summary = summarize_series(series)
    summary["event_count"] = len(events)
    reliable_ratio = float(summary["reliable_frame_ratio"])
    overall_level = "高" if reliable_ratio >= 0.75 else "中" if reliable_ratio >= 0.45 else "低"
    reasons = []
    if not baseline:
        reasons.append("未获得可用强度样本，无法建立个人基线")
    if reliable_ratio < 0.45:
        reasons.append("多数抽样帧可靠性偏低")
    if not reasons:
        reasons.append("抽样帧可靠性比例满足门控要求")
    _report(progress_callback, 1.0, "时间轴与摘要整理完成")
    return {
        "series": series,
        "baseline": baseline,
        "events": events,
        "reliability": {"level": overall_level, "reasons": reasons},
        "summary": summary,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "meta": {
            "source_fps": source_fps,
            "sample_fps": sample_fps,
            "sample_step": step,
            "sampled_frames": sampled,
            "scope": "可见表情强度代理，不推断真实心理状态",
        },
    }


def face_bbox(box: tuple[int, int, int, int]):
    return box
