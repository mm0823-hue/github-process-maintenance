"""Image I/O helpers that preserve RGB order at API boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def read_image_rgb(path: PathLike) -> np.ndarray:
    path = Path(path)
    content = np.fromfile(str(path), dtype=np.uint8)
    image_bgr = cv2.imdecode(content, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"无法读取图像：{path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def decode_image_rgb(content: bytes) -> np.ndarray:
    image_bgr = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image_bgr is None:
        raise ValueError("图像字节无法解码")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            finite = array[np.isfinite(array)]
            if finite.size and float(finite.max()) <= 1.0:
                array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.ndim == 3 and array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    if array.ndim == 3 and array.shape[2] == 3:
        return array
    raise ValueError(f"不支持的图像形状：{array.shape}")


def write_image_rgb(path: PathLike, image_rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = ensure_rgb_uint8(image_rgb)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(path.suffix or ".png", image_bgr)
    if not success:
        raise ValueError(f"无法编码图像：{path}")
    encoded.tofile(str(path))
