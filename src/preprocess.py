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
    method: str = "eye_similarity"
    fallback_reason: Optional[str] = None


def _alignment_output_issue(
    image_rgb: np.ndarray,
    matrix: np.ndarray,
    output_size: int,
) -> Optional[str]:
    if image_rgb.shape[:2] != (output_size, output_size):
        return "输出尺寸不正确"
    if image_rgb.ndim not in (2, 3):
        return "输出通道格式不正确"
    if not np.isfinite(matrix).all():
        return "仿射矩阵包含非有限值"
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    determinant = float(np.linalg.det(linear))
    if not np.isfinite(determinant) or abs(determinant) < 1e-8:
        return "仿射矩阵退化"
    gray = (
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        if image_rgb.ndim == 3
        else image_rgb
    )
    if float(np.std(gray)) < 1.0:
        return "对齐结果近似常数图像"
    return None


def _box_alignment_fallback(
    image_rgb: np.ndarray,
    box: Sequence[float],
    output_size: int,
    reason: str,
) -> AlignmentResult:
    if len(box) < 4:
        raise ValueError("缺少有效人脸框")
    height, width = image_rgb.shape[:2]
    x, y, box_width, box_height = [float(value) for value in box[:4]]
    if not np.isfinite([x, y, box_width, box_height]).all():
        raise ValueError("人脸框包含非有限值")
    if box_width <= 0 or box_height <= 0:
        raise ValueError("人脸框无有效面积")

    side = max(box_width, box_height) * 1.15
    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    source = np.array(
        [
            [center_x - side / 2.0, center_y - side / 2.0],
            [center_x + side / 2.0, center_y - side / 2.0],
            [center_x - side / 2.0, center_y + side / 2.0],
        ],
        dtype=np.float32,
    )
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
    issue = _alignment_output_issue(aligned, matrix, output_size)
    if issue:
        raise ValueError(f"人脸框回退对齐无效：{issue}")
    return AlignmentResult(
        aligned,
        matrix,
        0.0,
        method="box_fallback",
        fallback_reason=reason,
    )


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
    if output_size < 16:
        raise ValueError("对齐输出尺寸过小")
    if image_rgb.ndim not in (2, 3) or image_rgb.size == 0:
        raise ValueError("输入图像为空或格式无效")

    fallback_reason = None
    if landmarks is not None and np.asarray(landmarks).shape[0] >= 68:
        points = np.asarray(landmarks, dtype=np.float32)
        if not np.isfinite(points).all():
            fallback_reason = "关键点包含非有限值"
        else:
            left_eye = points[36:42].mean(axis=0)
            right_eye = points[42:48].mean(axis=0)
            delta = right_eye - left_eye
            interocular = float(np.linalg.norm(delta))
            minimum_distance = max(2.0, min(image_rgb.shape[:2]) * 0.005)
            if not np.isfinite(interocular) or interocular < minimum_distance:
                fallback_reason = "双眼点距离过小，无法稳定估计相似变换"
            else:
                source = np.stack([left_eye, right_eye]).astype(np.float32)
                target = np.array(
                    [
                        [output_size * 0.30, output_size * 0.40],
                        [output_size * 0.70, output_size * 0.40],
                    ],
                    dtype=np.float32,
                )
                theta = float(np.arctan2(float(delta[1]), float(delta[0])))
                source_center = source.mean(axis=0)
                target_center = target.mean(axis=0)
                scale = float(
                    np.linalg.norm(target[1] - target[0]) / interocular
                )
                cosine = float(np.cos(theta))
                sine = float(np.sin(theta))
                a = scale * cosine
                b = scale * sine
                matrix = np.array(
                    [
                        [
                            a,
                            b,
                            target_center[0]
                            - a * source_center[0]
                            - b * source_center[1],
                        ],
                        [
                            -b,
                            a,
                            target_center[1]
                            + b * source_center[0]
                            - a * source_center[1],
                        ],
                    ],
                    dtype=np.float32,
                )
                aligned = cv2.warpAffine(
                    image_rgb,
                    matrix,
                    (output_size, output_size),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                mapped = cv2.transform(
                    source.reshape(1, -1, 2),
                    matrix,
                ).reshape(-1, 2)
                mapping_error = float(
                    np.max(np.linalg.norm(mapped - target, axis=1))
                )
                issue = _alignment_output_issue(
                    aligned,
                    matrix,
                    output_size,
                )
                if issue is None and mapping_error > 1.5:
                    issue = f"双眼映射误差过大：{mapping_error:.3f}px"
                if issue is None:
                    roll = float(np.degrees(theta))
                    return AlignmentResult(
                        aligned,
                        matrix,
                        roll,
                        method="eye_similarity",
                    )
                fallback_reason = issue
    else:
        fallback_reason = "未获得足够的 68 点关键点"

    return _box_alignment_fallback(
        image_rgb,
        box,
        output_size,
        fallback_reason or "双眼对齐不可用",
    )


def resize_face_bilinear(image_rgb: np.ndarray, size: int = 128) -> np.ndarray:
    return cv2.resize(
        image_rgb,
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )
