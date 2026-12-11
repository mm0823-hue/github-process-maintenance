"""Observable reliability gating without psychological inference."""

from __future__ import annotations

from typing import Mapping, Optional


def assess_reliability(
    quality: Mapping[str, object],
    *,
    face_detected: bool,
    landmark_available: bool,
    classifier_available: bool,
    confidence: Optional[float] = None,
    roll_deg: Optional[float] = None,
) -> dict:
    score = 1.0
    reasons = []
    quality_level = str(quality.get("quality_level", "低"))
    if quality_level == "中":
        score -= 0.18
        reasons.append("图像质量等级为中")
    elif quality_level == "低":
        score -= 0.45
        reasons.append("图像质量等级为低")
    if not face_detected:
        score = 0.0
        reasons.append("未检测到可靠人脸")
    if not landmark_available:
        score -= 0.20
        reasons.append("68 点关键点不可用")
    if not classifier_available:
        score -= 0.18
        reasons.append("表情 SVM 模型尚未训练或未加载")
    if confidence is None:
        score -= 0.10
        reasons.append("没有分类置信度")
    elif confidence < 0.40:
        score -= 0.22
        reasons.append("表情分类置信度偏低")
    if roll_deg is not None and abs(float(roll_deg)) > 20.0:
        score -= 0.25
        reasons.append("头部侧转角度较大")
    face_ratio = quality.get("face_ratio")
    if face_ratio is not None and float(face_ratio) < 0.03:
        score -= 0.15
        reasons.append("人脸占画面比例偏小")
    score = max(0.0, min(1.0, score))
    level = "高" if score >= 0.75 else "中" if score >= 0.45 else "低"
    if not reasons:
        reasons.append("质量、人脸和分类信号均可用")
    return {
        "level": level,
        "reasons": reasons,
        "score": round(score, 4),
    }
