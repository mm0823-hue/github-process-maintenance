"""Presentation-only annotation of an existing analysis result.

This module does not detect faces or infer expressions. It only draws the
coordinates and values already returned by the core service.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # Pillow is optional in the lightweight fallback environment.
    Image = None
    ImageDraw = None
    ImageFont = None

from web.contracts import ImageAnalysis


CLASS_NAMES = {
    "anger": "愤怒",
    "contempt": "轻蔑",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "快乐",
    "sad": "悲伤",
    "surprise": "惊讶",
    "uncertain": "不确定",
}

FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


@dataclass
class FinalAnnotation:
    image: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)


def _load_font(size: int):
    if ImageFont is None:
        return None
    for path in FONT_CANDIDATES:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _as_rgb_array(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        return None
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0) * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array[:, :, :3])


def _display_class(label: Optional[str]) -> str:
    if not label:
        return "未返回"
    normalized = label.strip().lower()
    return CLASS_NAMES.get(normalized, label.strip())


def build_final_annotation(analysis: ImageAnalysis) -> FinalAnnotation:
    """Draw bbox, top class, confidence, status, and intensity from core output."""
    warnings: List[str] = []
    if Image is None or ImageDraw is None:
        return FinalAnnotation(
            warnings=["当前环境缺少 Pillow，无法生成最终标注图。"]
        )
    original = _as_rgb_array(analysis.original)
    if original is None:
        return FinalAnnotation(
            warnings=["核心未返回可用的原始图像，无法生成最终标注图。"]
        )

    coordinates = analysis.face_box_coordinates
    if coordinates is None:
        return FinalAnnotation(
            warnings=["核心未返回人脸框坐标，未生成可能误导的最终标注图。"]
        )

    height, width = original.shape[:2]
    x, y, box_width, box_height = coordinates
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(0, min(width - 1, int(round(x + box_width))))
    y1 = max(0, min(height - 1, int(round(y + box_height))))
    if x1 <= x0 or y1 <= y0:
        return FinalAnnotation(
            warnings=["核心返回的人脸框坐标无有效面积，未生成最终标注图。"]
        )

    if analysis.label is None:
        warnings.append("分类类别未返回，图中标为“未返回”。")
    if analysis.confidence is None:
        warnings.append("分类置信度未返回，图中标为“未返回”。")
    if analysis.intensity is None:
        warnings.append("融合强度未返回，图中标为“未返回”。")

    image = Image.fromarray(original).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    status = (analysis.classification_status or "").lower()
    uncertain = "uncertain" in status or "不确定" in status
    box_color = (245, 166, 35, 255) if uncertain else (20, 190, 120, 255)
    draw.rectangle((x0, y0, x1, y1), outline=box_color, width=max(2, width // 320))

    label = _display_class(analysis.label)
    confidence = (
        f"{analysis.confidence:.1%}"
        if analysis.confidence is not None
        else "未返回"
    )
    intensity = (
        f"{analysis.intensity:.3f}"
        if analysis.intensity is not None
        else "未返回"
    )
    lines = [
        f"类别：{label}",
        f"置信度：{confidence}",
        f"融合强度：{intensity}",
    ]
    if uncertain:
        lines.append("分类状态：不确定")

    scale = max(0.7, min(2.2, min(width, height) / 620.0))
    font_size = max(16, int(23 * scale))
    font = _load_font(font_size)
    line_gap = max(4, int(7 * scale))
    padding = max(10, int(14 * scale))

    text_widths = []
    text_heights = []
    for line in lines:
        try:
            box = draw.textbbox((0, 0), line, font=font)
            text_widths.append(box[2] - box[0])
            text_heights.append(box[3] - box[1])
        except Exception:
            text_widths.append(len(line) * font_size)
            text_heights.append(font_size)
    panel_width = min(
        width - 2 * padding,
        max(text_widths, default=0) + 2 * padding,
    )
    panel_height = (
        sum(text_heights)
        + line_gap * max(0, len(lines) - 1)
        + 2 * padding
    )
    panel_x = max(padding, 8)
    if y0 >= panel_height + 2 * padding:
        panel_y = max(8, y0 - panel_height - padding)
    else:
        panel_y = max(8, min(height - panel_height - 8, y0 + padding))

    draw.rounded_rectangle(
        (
            panel_x,
            panel_y,
            panel_x + panel_width,
            panel_y + panel_height,
        ),
        radius=max(8, int(12 * scale)),
        fill=(14, 24, 42, 220),
        outline=box_color,
        width=max(1, int(2 * scale)),
    )
    cursor_y = panel_y + padding
    for line, line_height in zip(lines, text_heights):
        draw.text(
            (panel_x + padding, cursor_y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
        )
        cursor_y += line_height + line_gap

    annotated = Image.alpha_composite(image, overlay).convert("RGB")
    return FinalAnnotation(image=np.asarray(annotated), warnings=warnings)
