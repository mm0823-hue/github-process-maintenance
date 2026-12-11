"""HOG, LBP, and interpretable facial geometry features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

GEOMETRY_FEATURE_NAMES = (
    "mouth_open_ratio",
    "mouth_width_ratio",
    "left_eye_open_ratio",
    "right_eye_open_ratio",
    "brow_height_ratio",
    "nose_mouth_ratio",
    "mouth_center_offset_ratio",
    "geometry_available",
)


@dataclass(frozen=True)
class FeatureBundle:
    vector: np.ndarray
    hog_length: int
    lbp_length: int
    geometry_length: int
    geometry_available: bool

    def as_dict(self) -> dict:
        return {
            "hog_length": self.hog_length,
            "lbp_length": self.lbp_length,
            "geometry_length": self.geometry_length,
            "geometry_available": self.geometry_available,
            "total_length": int(self.vector.size),
        }


def extract_feature_vector(
    aligned_face_rgb: np.ndarray,
    landmarks: Optional[np.ndarray],
    face_box: Optional[Sequence[float]] = None,
    include_lbp: bool = True,
    include_geometry: bool = True,
    image_size: int = 128,
) -> FeatureBundle:
    gray = _resized_gray(aligned_face_rgb, image_size)
    hog_vector = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)
    parts = [hog_vector]

    lbp_vector = (
        lbp_histogram(gray)
        if include_lbp
        else np.zeros(10, dtype=np.float32)
    )
    parts.append(lbp_vector)

    geometry_vector, available = (
        geometry_features(landmarks, face_box)
        if include_geometry
        else (np.zeros(len(GEOMETRY_FEATURE_NAMES), np.float32), False)
    )
    parts.append(geometry_vector)
    return FeatureBundle(
        vector=np.concatenate(parts).astype(np.float32),
        hog_length=int(hog_vector.size),
        lbp_length=int(lbp_vector.size),
        geometry_length=int(geometry_vector.size),
        geometry_available=available,
    )


def lbp_histogram(gray: np.ndarray) -> np.ndarray:
    codes = local_binary_pattern(
        gray,
        P=8,
        R=1.0,
        method="uniform",
    )
    histogram, _ = np.histogram(
        codes,
        bins=np.arange(0, 11),
        range=(0, 10),
    )
    normalized = histogram.astype(np.float32)
    normalized /= max(1.0, float(normalized.sum()))
    return normalized


def geometry_features(
    landmarks: Optional[np.ndarray],
    face_box: Optional[Sequence[float]] = None,
) -> tuple[np.ndarray, bool]:
    if landmarks is None or np.asarray(landmarks).shape != (68, 2):
        return np.zeros(len(GEOMETRY_FEATURE_NAMES), dtype=np.float32), False
    points = np.asarray(landmarks, dtype=np.float32)
    left_eye = np.linalg.norm(points[36] - points[39])
    right_eye = np.linalg.norm(points[42] - points[45])
    interocular = float(np.linalg.norm(points[36:42].mean(0) - points[42:48].mean(0)))
    scale = max(1.0, interocular)
    mouth_open = float(np.linalg.norm(points[62] - points[66])) / scale
    mouth_width = float(np.linalg.norm(points[48] - points[54])) / scale
    left_eye_open = float(left_eye) / scale
    right_eye_open = float(right_eye) / scale
    brow_height = float(
        np.mean(np.linalg.norm(points[19:24] - points[36:41], axis=1))
    ) / scale
    nose_mouth = float(np.linalg.norm(points[33] - points[51])) / scale
    mouth_center_x = float(points[48:68, 0].mean())
    face_center_x = float(points[:, 0].mean())
    mouth_center_offset = (mouth_center_x - face_center_x) / scale
    if face_box is not None and len(face_box) >= 4:
        face_center_x = float(face_box[0]) + float(face_box[2]) / 2.0
        mouth_center_offset = (mouth_center_x - face_center_x) / scale
    vector = np.array(
        [
            mouth_open,
            mouth_width,
            left_eye_open,
            right_eye_open,
            brow_height,
            nose_mouth,
            mouth_center_offset,
            1.0,
        ],
        dtype=np.float32,
    )
    finite = np.isfinite(vector)
    vector[~finite] = 0.0
    return vector, True


def _resized_gray(image_rgb: np.ndarray, size: int) -> np.ndarray:
    gray = (
        image_rgb
        if image_rgb.ndim == 2
        else cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    )
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
