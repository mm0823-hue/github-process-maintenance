"""Personal baseline and interpretable sliding-window event detection."""

from __future__ import annotations

from statistics import median
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


def robust_baseline(values: Iterable[Optional[float]]) -> Dict[str, float]:
    finite = np.asarray(
        [float(value) for value in values if value is not None],
        dtype=np.float64,
    )
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {}
    center = float(median(finite.tolist()))
    mad = float(median(np.abs(finite - center).tolist()))
    return {
        "count": int(finite.size),
        "median": center,
        "mad": mad,
        "p10": float(np.percentile(finite, 10)),
        "p90": float(np.percentile(finite, 90)),
    }


def low_expression_threshold(
    baseline: Mapping[str, float],
    absolute_floor: float = 0.15,
) -> float:
    if not baseline:
        return absolute_floor
    return max(
        absolute_floor,
        float(baseline.get("p10", absolute_floor)),
        float(baseline.get("median", 0.0)) - 1.5 * float(baseline.get("mad", 0.0)),
    )


def detect_events(
    series: Sequence[Mapping[str, object]],
    baseline: Mapping[str, float],
    min_duration_s: float = 3.0,
    recovery_tolerance_s: float = 2.0,
) -> List[dict]:
    """Detect sustained low expression and unreliable segments.

    This deliberately reports observable timeline segments rather than an
    inferred emotion or anxiety state.
    """
    del recovery_tolerance_s
    if not series:
        return []
    threshold = low_expression_threshold(baseline)
    events: List[dict] = []
    active_start: Optional[float] = None
    active_end: Optional[float] = None
    active_values: List[float] = []

    def flush() -> None:
        nonlocal active_start, active_end, active_values
        if active_start is None or active_end is None:
            return
        if active_end - active_start + 0.5 >= min_duration_s:
            events.append(
                {
                    "start_s": round(active_start, 3),
                    "end_s": round(active_end, 3),
                    "type": "持续低表达",
                    "reliability": "中",
                    "evidence": (
                        f"{len(active_values)} 个抽样点平均强度 "
                        f"{np.mean(active_values):.3f}，低于阈值 {threshold:.3f}"
                    ),
                }
            )
        active_start = None
        active_end = None
        active_values = []

    unreliable_start: Optional[float] = None
    unreliable_end: Optional[float] = None
    for row in series:
        time_s = float(row.get("time_s", 0.0))
        intensity = row.get("intensity")
        reliable = str(row.get("reliability", "低")) != "低"
        if intensity is not None and reliable and float(intensity) <= threshold:
            if active_start is None:
                active_start = time_s
            active_end = time_s
            active_values.append(float(intensity))
        else:
            flush()
        if not reliable:
            if unreliable_start is None:
                unreliable_start = time_s
            unreliable_end = time_s
        elif unreliable_start is not None and unreliable_end is not None:
            if unreliable_end - unreliable_start >= 1.0:
                events.append(
                    {
                        "start_s": round(unreliable_start, 3),
                        "end_s": round(unreliable_end, 3),
                        "type": "数据不可靠",
                        "reliability": "低",
                        "evidence": "人脸、质量或置信度信号不足",
                    }
                )
            unreliable_start = None
            unreliable_end = None
    flush()
    if unreliable_start is not None and unreliable_end is not None:
        events.append(
            {
                "start_s": round(unreliable_start, 3),
                "end_s": round(unreliable_end, 3),
                "type": "数据不可靠",
                "reliability": "低",
                "evidence": "人脸、质量或置信度信号不足",
            }
        )
    return sorted(events, key=lambda item: float(item["start_s"]))


def summarize_series(series: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    if not series:
        return {
            "processed_frames": 0,
            "reliable_frame_ratio": 0.0,
            "mean_intensity": None,
            "event_count": 0,
        }
    intensities = [
        float(row["intensity"])
        for row in series
        if row.get("intensity") is not None
    ]
    reliable_count = sum(
        str(row.get("reliability", "低")) != "低" for row in series
    )
    return {
        "processed_frames": len(series),
        "reliable_frame_ratio": round(reliable_count / len(series), 4),
        "mean_intensity": (
            round(float(np.mean(intensities)), 4) if intensities else None
        ),
        "event_count": 0,
    }
