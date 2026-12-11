"""Face cropping, eye-based similarity alignment, and bilinear resampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentResult:
    image: np.ndarray
    matrix: np.ndarray
    roll_deg: float
    interpolation: str = "bilinear"


def crop_face(
    image_rgb: np.ndarray,
    box: Sequence[float],
    padding: float = 0.12,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    height, width = image_rgb.shape[:2]
    x, y, box_width, box_height = [float(value) for value in box[:4]]
    pad_x = box_width * padding
    pad_y = box_height * padding
    x0 = max(0, int(round(x - pad_x)))
    y0 = max(0, int(round(y - pad_y)))
    x1 = min(width, int(round(x + box_width + pad_x)))
    y1 = min(height, int(round(y + box_height + pad_y)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("人脸框无有效面积")
    return image_rgb[y0:y1, x0:x1].copy(), (x0, y0, x1 - x0, y1 - y0)


def align_face_by_eyes(
    image_rgb: np.ndarray,
    landmarks: Optional[np.ndarray],
    box: Sequence[float],
    output_size: int = 160,
) -> AlignmentResult:
    """Align with a similarity transform and bilinear interpolation."""
    if landmarks is not None and np.asarray(landmarks).shape[0] >= 68:
        points = np.asarray(landmarks, dtype=np.float32)
        left_eye = points[36:42].mean(axis=0)
        right_eye = points[42:48].mean(axis=0)
        source = np.stack(
            [left_eye, right_eye, left_eye + np.array([0.0, 1.0], np.float32)]
        )
        target = np.array(
            [
                [output_size * 0.30, output_size * 0.40],
                [output_size * 0.70, output_size * 0.40],
                [output_size * 0.30, output_size * 0.80],
            ],
            dtype=np.float32,
        )
        matrix, _ = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.LMEDS,
        )
        if matrix is not None:
            aligned = cv2.warpAffine(
                image_rgb,
                matrix,
                (output_size, output_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            delta = right_eye - left_eye
            roll = float(
                np.degrees(np.arctan2(float(delta[1]), float(delta[0])))
            )
            return AlignmentResult(aligned, matrix.astype(np.float32), roll)

    if len(box) < 4:
        raise ValueError("缺少有效人脸框")
    x, y, width, height = [float(value) for value in box[:4]]
    side = max(width, height) * 1.15
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    x0 = int(round(center_x - side / 2.0))
    y0 = int(round(center_y - side / 2.0))
    x1 = int(round(center_x + side / 2.0))
    y1 = int(round(center_y + side / 2.0))
    source = np.array([[x0, y0], [x1, y0], [x0, y1]], dtype=np.float32)
    target = np.array(
        [[0, 0], [output_size - 1, 0], [0, output_size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getAffineTransform(source, target)
    aligned = cv2.warpAffine(
        image_rgb,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return AlignmentResult(aligned, matrix, 0.0)


def resize_face_bilinear(image_rgb: np.ndarray, size: int = 128) -> np.ndarray:
    return cv2.resize(
        image_rgb,
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )
