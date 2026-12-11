"""Grayscale statistics, exposure checks, and Laplacian blur measurement."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import cv2
import numpy as np


def assess_quality(
    image_rgb: np.ndarray,
    face_box: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    gray = _gray(image_rgb)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probabilities = histogram / max(1.0, float(histogram.sum()))
    positive = probabilities[probabilities > 0]
    entropy = float(-np.sum(positive * np.log2(positive)))
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    brightness = float(gray.mean())
    lap_var = float(laplacian.var())
    overexposed = float(np.mean(gray >= 245))
    underexposed = float(np.mean(gray <= 10))
    face_ratio = None
    face_brightness = None
    face_overexposed = None
    face_lap_var = None
    if face_box is not None and len(face_box) >= 4:
        x, y, width, height = [float(value) for value in face_box[:4]]
        face_ratio = float(
            min(
                1.0,
                max(0.0, width * height / float(gray.shape[0] * gray.shape[1])),
            )
        )
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(gray.shape[1], int(round(x + width)))
        y1 = min(gray.shape[0], int(round(y + height)))
        face_gray = gray[y0:y1, x0:x1]
        if face_gray.size:
            face_brightness = float(face_gray.mean())
            face_overexposed = float(np.mean(face_gray >= 245))
            face_lap_var = float(
                cv2.Laplacian(face_gray, cv2.CV_64F).var()
            )

    level = "高"
    reasons = []
    clarity_value = lap_var if face_lap_var is None else face_lap_var
    exposure_brightness = (
        brightness if face_brightness is None else face_brightness
    )
    exposure_ratio = (
        overexposed if face_overexposed is None else face_overexposed
    )
    if clarity_value < 30.0:
        level = "低"
        reasons.append("Laplacian 方差过低，图像可能模糊")
    elif clarity_value < 80.0:
        level = "中"
        reasons.append("图像清晰度一般")
    if exposure_brightness < 45.0 or exposure_brightness > 215.0:
        level = "低"
        reasons.append("整体过暗或过亮")
    elif exposure_brightness < 65.0 or exposure_brightness > 195.0:
        if level == "高":
            level = "中"
        reasons.append("亮度接近不适区间")
    if exposure_ratio > 0.20:
        level = "低"
        reasons.append("过曝像素比例较高")
    if underexposed > 0.20:
        level = "低"
        reasons.append("暗部像素比例较高")
    if face_ratio is not None and face_ratio < 0.015:
        level = "低"
        reasons.append("人脸区域占画面比例过小")

    return {
        "brightness": round(brightness, 4),
        "contrast_std": round(float(gray.std()), 4),
        "laplacian_var": round(lap_var, 4),
        "overexposed_ratio": round(overexposed, 6),
        "underexposed_ratio": round(underexposed, 6),
        "entropy_bits": round(entropy, 4),
        "face_ratio": None if face_ratio is None else round(face_ratio, 6),
        "face_brightness": (
            None if face_brightness is None else round(face_brightness, 4)
        ),
        "face_overexposed_ratio": (
            None if face_overexposed is None else round(face_overexposed, 6)
        ),
        "face_laplacian_var": (
            None if face_lap_var is None else round(face_lap_var, 4)
        ),
        "quality_level": level,
        "quality_reasons": reasons,
    }


def suggested_gamma(quality: Dict[str, object]) -> float:
    brightness = float(quality.get("brightness") or 128.0)
    if brightness < 70.0:
        return 0.75
    if brightness > 190.0:
        return 1.25
    return 1.0


def apply_gamma(image_rgb: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0:
        raise ValueError("gamma 必须大于 0")
    normalized = image_rgb.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _gray(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.uint8, copy=False)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
