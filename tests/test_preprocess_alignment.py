import numpy as np
import pytest

from src.preprocess import align_face_by_eyes


def _gradient_image() -> np.ndarray:
    x = np.linspace(0, 255, 240, dtype=np.uint8)
    y = np.linspace(0, 255, 180, dtype=np.uint8)
    red = np.tile(x, (180, 1))
    green = np.tile(y[:, None], (1, 240))
    blue = ((red.astype(np.uint16) + green.astype(np.uint16)) // 2).astype(
        np.uint8
    )
    return np.stack([red, green, blue], axis=2)


def test_eye_alignment_is_stable_and_valid():
    image = _gradient_image()
    landmarks = np.zeros((68, 2), dtype=np.float32)
    landmarks[36:42] = [[80, 70], [86, 68], [92, 70], [92, 74], [86, 76], [80, 74]]
    landmarks[42:48] = [[130, 70], [136, 68], [142, 70], [142, 74], [136, 76], [130, 74]]

    result = align_face_by_eyes(image, landmarks, (55, 40, 120, 110), 160)

    assert result.method == "eye_similarity"
    assert result.fallback_reason is None
    assert result.image.shape == (160, 160, 3)
    assert np.isfinite(result.matrix).all()
    assert np.std(result.image) >= 1.0


def test_degenerate_eye_points_fall_back_to_valid_box_alignment():
    image = _gradient_image()
    landmarks = np.zeros((68, 2), dtype=np.float32)
    landmarks[36:42] = 80.0
    landmarks[42:48] = 80.0

    result = align_face_by_eyes(image, landmarks, (55, 40, 120, 110), 160)

    assert result.method == "box_fallback"
    assert result.fallback_reason
    assert result.image.shape == (160, 160, 3)
    assert np.isfinite(result.matrix).all()
    assert np.std(result.image) >= 1.0


def test_constant_alignment_output_is_rejected():
    image = np.full((180, 240, 3), [0, 255, 0], dtype=np.uint8)
    landmarks = np.zeros((68, 2), dtype=np.float32)
    landmarks[36:42] = [
        [80, 70],
        [86, 68],
        [92, 70],
        [92, 74],
        [86, 76],
        [80, 74],
    ]
    landmarks[42:48] = [
        [130, 70],
        [136, 68],
        [142, 70],
        [142, 74],
        [136, 76],
        [130, 74],
    ]

    with pytest.raises(ValueError, match="回退对齐无效.*常数图像"):
        align_face_by_eyes(image, landmarks, (55, 40, 120, 110), 160)
