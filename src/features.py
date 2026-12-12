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

ENHANCED_GEOMETRY_FEATURE_NAMES = (
    "mouth_width_ratio",
    "mouth_aspect_ratio",
    "mouth_open_ratio",
    "upper_lower_lip_ratio",
    "corner_elevation_ratio",
    "corner_asymmetry_ratio",
    "mouth_area_ratio",
    "left_eye_aspect_ratio",
    "right_eye_aspect_ratio",
    "eye_asymmetry_ratio",
    "brow_eye_gap_ratio",
    "nose_lip_distance_ratio",
    "nose_mouth_width_ratio",
    "mouth_center_offset_ratio",
    "lower_face_ratio",
)


@dataclass(frozen=True)
class FeatureBundle:
    vector: np.ndarray
    hog_length: int
    lbp_length: int
    geometry_length: int
    geometry_available: bool
    geometry_mode: str = "basic"

    def as_dict(self) -> dict:
        return {
            "hog_length": self.hog_length,
            "lbp_length": self.lbp_length,
            "geometry_length": self.geometry_length,
            "geometry_available": self.geometry_available,
            "geometry_mode": self.geometry_mode,
            "total_length": int(self.vector.size),
        }


def extract_feature_vector(
    aligned_face_rgb: np.ndarray,
    landmarks: Optional[np.ndarray],
    face_box: Optional[Sequence[float]] = None,
    include_lbp: bool = True,
    include_geometry: bool = True,
    image_size: int = 128,
    hog_orientations: int = 9,
    hog_pixels_per_cell: tuple[int, int] = (8, 8),
    hog_cells_per_block: tuple[int, int] = (2, 2),
    geometry_mode: str = "basic",
) -> FeatureBundle:
    gray = _resized_gray(aligned_face_rgb, image_size)
    hog_vector = hog(
        gray,
        orientations=int(hog_orientations),
        pixels_per_cell=hog_pixels_per_cell,
        cells_per_block=hog_cells_per_block,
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

    if not include_geometry:
        geometry_length = (
            len(ENHANCED_GEOMETRY_FEATURE_NAMES)
            if geometry_mode == "enhanced"
            else len(GEOMETRY_FEATURE_NAMES)
        )
        geometry_vector, available = (
            np.zeros(geometry_length, dtype=np.float32),
            False,
        )
    elif geometry_mode == "basic":
        geometry_vector, available = geometry_features(landmarks, face_box)
    elif geometry_mode == "enhanced":
        geometry_vector, available = enhanced_geometry_features(landmarks)
    else:
        raise ValueError(f"未知几何特征模式：{geometry_mode}")
    parts.append(geometry_vector)
    return FeatureBundle(
        vector=np.concatenate(parts).astype(np.float32),
        hog_length=int(hog_vector.size),
        lbp_length=int(lbp_vector.size),
        geometry_length=int(geometry_vector.size),
        geometry_available=available,
        geometry_mode=geometry_mode,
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


def enhanced_geometry_features(
    landmarks: Optional[np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Compute normalized mouth/eye descriptors useful for expression groups.

    Image coordinates have y increasing downward. Therefore a raised mouth
    corner has a smaller y value than the mouth centre, producing a positive
    corner-elevation feature.
    """
    if landmarks is None or np.asarray(landmarks).shape != (68, 2):
        return (
            np.zeros(
                len(ENHANCED_GEOMETRY_FEATURE_NAMES),
                dtype=np.float32,
            ),
            False,
        )
    points = np.asarray(landmarks, dtype=np.float64)
    left_center = points[36:42].mean(axis=0)
    right_center = points[42:48].mean(axis=0)
    interocular = float(np.linalg.norm(right_center - left_center))
    if not np.isfinite(interocular) or interocular < 1.0:
        return (
            np.zeros(
                len(ENHANCED_GEOMETRY_FEATURE_NAMES),
                dtype=np.float32,
            ),
            False,
        )

    mouth_width = float(np.linalg.norm(points[48] - points[54]))
    inner_open = float(np.linalg.norm(points[62] - points[66]))
    outer_open = float(np.linalg.norm(points[51] - points[57]))
    mouth_aspect = inner_open / max(1.0, mouth_width)
    mouth_area = float(
        cv2.contourArea(points[48:60].astype(np.float32))
    ) / (interocular * interocular)

    corner_y = float((points[48, 1] + points[54, 1]) / 2.0)
    inner_mouth_y = float(points[60:68, 1].mean())
    corner_elevation = (inner_mouth_y - corner_y) / interocular
    corner_asymmetry = abs(
        float(points[48, 1] - points[54, 1])
    ) / interocular
    mouth_center = points[48:55].mean(axis=0)
    nose_center = points[27:36].mean(axis=0)
    mouth_center_offset = (
        float(mouth_center[0] - nose_center[0]) / interocular
    )

    left_eye_width = float(np.linalg.norm(points[36] - points[39]))
    right_eye_width = float(np.linalg.norm(points[42] - points[45]))
    left_eye_vertical = float(
        (np.linalg.norm(points[37] - points[41])
         + np.linalg.norm(points[38] - points[40]))
        / 2.0
    )
    right_eye_vertical = float(
        (np.linalg.norm(points[43] - points[47])
         + np.linalg.norm(points[44] - points[46]))
        / 2.0
    )
    left_ear = left_eye_vertical / max(1.0, left_eye_width)
    right_ear = right_eye_vertical / max(1.0, right_eye_width)

    brow_eye_gap = float(
        (
            np.linalg.norm(points[19:24] - points[36:41], axis=1).mean()
            + np.linalg.norm(points[24:29] - points[42:47], axis=1).mean()
        )
        / 2.0
    ) / interocular
    nose_lip_distance = float(
        np.linalg.norm(points[33] - points[51:54].mean(axis=0))
    ) / interocular
    nose_mouth_width = float(np.linalg.norm(points[31] - points[35])) / max(
        1.0,
        mouth_width,
    )
    lower_face = float(mouth_center[1] - (left_center[1] + right_center[1]) / 2.0)
    lower_face /= interocular

    vector = np.asarray(
        [
            mouth_width / interocular,
            mouth_aspect,
            inner_open / interocular,
            outer_open / interocular,
            corner_elevation,
            corner_asymmetry,
            mouth_area,
            left_ear,
            right_ear,
            abs(left_ear - right_ear),
            brow_eye_gap,
            nose_lip_distance,
            nose_mouth_width,
            mouth_center_offset,
            lower_face,
        ],
        dtype=np.float32,
    )
    vector[~np.isfinite(vector)] = 0.0
    return vector, True


def _resized_gray(image_rgb: np.ndarray, size: int) -> np.ndarray:
    gray = (
        image_rgb
        if image_rgb.ndim == 2
        else cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    )
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
