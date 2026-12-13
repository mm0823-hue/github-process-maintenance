"""Normalization layer between the web application and the core algorithm.

The core algorithm owns image processing, classification, intensity estimation,
baseline construction, event detection, and reliability decisions. This module
only validates and reshapes its return values for presentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


class ContractError(ValueError):
    """Raised when the core module returns an unusable payload."""


@dataclass
class Reliability:
    level: str = "未返回"
    reasons: List[str] = field(default_factory=list)
    score: Optional[float] = None


@dataclass
class ImageAnalysis:
    original: Any = None
    face_box: Any = None
    landmarks: Any = None
    aligned_face: Any = None
    final_annotation: Any = None
    final_annotation_warnings: List[str] = field(default_factory=list)
    face_box_coordinates: Optional[Tuple[float, float, float, float]] = None
    label: Optional[str] = None
    top_label: Optional[str] = None
    classification_status: str = "未返回"
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    intensity: Optional[float] = None
    intensity_parts: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)
    reliability: Reliability = field(default_factory=Reliability)
    elapsed_s: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalAnalysis:
    series: List[Dict[str, Any]] = field(default_factory=list)
    baseline: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    reliability: Reliability = field(default_factory=Reliability)
    summary: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


def _get(payload: Mapping[str, Any], *paths: str, default: Any = None) -> Any:
    for path in paths:
        current: Any = payload
        found = True
        for part in path.split("."):
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            else:
                found = False
                break
        if found and current is not None:
            return current
    return default


def _mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _box_coordinates(value: Any) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) < 4:
            return None
        numbers = tuple(_optional_float(item) for item in value[:4])
        if any(item is None for item in numbers):
            return None
        return tuple(float(item) for item in numbers)  # type: ignore[return-value]
    return None


def _probabilities(value: Any) -> Dict[str, float]:
    if isinstance(value, Mapping):
        items: Iterable[Tuple[Any, Any]] = value.items()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        keys = [
            "anger",
            "contempt",
            "disgust",
            "fear",
            "happy",
            "sad",
            "surprise",
        ]
        items = zip(keys, value)
    else:
        return {}

    normalized: Dict[str, float] = {}
    for key, probability in items:
        number = _optional_float(probability)
        if number is None:
            continue
        normalized[str(key)] = number
    return normalized


def _reliability(value: Any, fallback_reasons: Any = None) -> Reliability:
    if isinstance(value, Mapping):
        level = _get(
            value,
            "level",
            "grade",
            "label",
            default="未返回",
        )
        reasons = _get(value, "reasons", "reason", default=[])
        score = _optional_float(_get(value, "score", "value"))
    else:
        level = value if value is not None else "未返回"
        reasons = fallback_reasons or []
        score = None

    if isinstance(reasons, str):
        reason_list = [reasons]
    elif isinstance(reasons, Sequence):
        reason_list = [str(reason) for reason in reasons if str(reason).strip()]
    else:
        reason_list = []

    return Reliability(
        level=str(level).strip() or "未返回",
        reasons=reason_list,
        score=score,
    )


def normalize_image_analysis(payload: Any, original: Any = None) -> ImageAnalysis:
    if not isinstance(payload, Mapping):
        raise ContractError("analyze_image 必须返回字典（Mapping）。")

    visuals = _mapping(_get(payload, "visuals", "images", default={}))
    prediction = _mapping(_get(payload, "prediction", "expression", default={}))
    intensity_payload = _get(payload, "intensity", default=None)
    if isinstance(intensity_payload, Mapping):
        intensity = _optional_float(
            _get(intensity_payload, "value", "score", "normalized")
        )
        intensity_parts = _mapping(
            _get(intensity_payload, "parts", "components", default={})
        )
    else:
        intensity = _optional_float(intensity_payload)
        intensity_parts = {}

    raw_label = _optional_str(
        _get(prediction, "label", "class_name", "category")
        or _get(payload, "label", "expression_label")
    )
    probabilities = _probabilities(
        _get(
            prediction,
            "probabilities",
            "class_probabilities",
            default=_get(payload, "probabilities"),
        )
    )
    top_label = _optional_str(
        _get(prediction, "top_label", "top_class", "preferred_label")
    )
    if top_label is None and probabilities:
        top_label = max(probabilities, key=probabilities.get)
    if (
        top_label is None
        and raw_label is not None
        and raw_label.lower() not in {"uncertain", "unknown"}
    ):
        top_label = raw_label

    confidence = _optional_float(
        _get(prediction, "confidence", default=_get(payload, "confidence"))
    )
    status_value = _optional_str(
        _get(prediction, "classification_status", "status", "certainty")
    )
    uncertain_value = _get(prediction, "uncertain")
    if status_value is None:
        if isinstance(uncertain_value, bool):
            status_value = "uncertain" if uncertain_value else "confident"
        elif raw_label is not None and raw_label.lower() in {"uncertain", "unknown"}:
            status_value = "uncertain"
        elif confidence is not None:
            status_value = "confident"
        else:
            status_value = "未返回"

    normalized = ImageAnalysis(
        original=visuals.get("original", original),
        face_box=visuals.get("face_box", _get(payload, "face_box_image")),
        landmarks=visuals.get(
            "landmarks",
            _get(payload, "landmarks_image", "keypoints_image"),
        ),
        aligned_face=visuals.get(
            "aligned_face",
            _get(payload, "aligned_face", "aligned_image"),
        ),
        face_box_coordinates=_box_coordinates(
            _get(
                payload,
                "meta.face.box",
                "face.box",
                "face_box.coordinates",
                "bbox",
                "box",
            )
        ),
        label=top_label or raw_label,
        top_label=top_label,
        classification_status=status_value,
        confidence=confidence,
        probabilities=probabilities,
        intensity=intensity,
        intensity_parts=intensity_parts,
        quality=_mapping(_get(payload, "quality", "image_quality", default={})),
        reliability=_reliability(
            _get(payload, "reliability", "quality.reliability"),
            fallback_reasons=_get(payload, "quality.reliability_reasons"),
        ),
        elapsed_s=_optional_float(
            _get(payload, "elapsed_s", "processing_time_s")
        ),
        meta=_mapping(_get(payload, "meta", "metadata", default={})),
        raw=dict(payload),
    )
    return normalized


def normalize_temporal_analysis(payload: Any) -> TemporalAnalysis:
    if not isinstance(payload, Mapping):
        raise ContractError("analyze_video 必须返回字典（Mapping）。")

    raw_series = _get(payload, "series", "frames", "timeline", default=[])
    series: List[Dict[str, Any]] = []
    if isinstance(raw_series, Sequence) and not isinstance(
        raw_series, (str, bytes)
    ):
        for index, row in enumerate(raw_series):
            if not isinstance(row, Mapping):
                continue
            time_s = _optional_float(
                _get(row, "time_s", "timestamp_s", "time", default=index)
            )
            aligned = dict(row)
            aligned["time_s"] = time_s if time_s is not None else float(index)
            series.append(aligned)

    events = []
    raw_events = _get(payload, "events", "problem_segments", default=[])
    if isinstance(raw_events, Sequence) and not isinstance(
        raw_events, (str, bytes)
    ):
        events = [dict(event) for event in raw_events if isinstance(event, Mapping)]

    baseline_payload = _get(payload, "baseline", "personal_baseline", default={})
    summary_payload = _get(payload, "summary", "training_summary", default={})

    return TemporalAnalysis(
        series=series,
        baseline=_mapping(baseline_payload),
        events=events,
        reliability=_reliability(
            _get(payload, "reliability", "overall_reliability")
        ),
        summary=_mapping(summary_payload),
        elapsed_s=_optional_float(
            _get(payload, "elapsed_s", "processing_time_s")
        ),
        meta=_mapping(_get(payload, "meta", "metadata", default={})),
        raw=dict(payload),
    )
