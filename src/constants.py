"""Shared constants and project paths."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPLUS_ROOT = PROJECT_ROOT / "CK+"
CKPLUS_DATA_DIR = CKPLUS_ROOT / "data"

EMOTION_CLASSES = (
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
)
LABEL_TO_EMOTION = {
    1: "anger",
    2: "contempt",
    3: "disgust",
    4: "fear",
    5: "happy",
    6: "sad",
    7: "surprise",
}
EMOTION_TO_LABEL = {value: key for key, value in LABEL_TO_EMOTION.items()}

CKPLUS_ARCHIVES = {
    "images": CKPLUS_DATA_DIR / "extended-cohn-kanade-images.zip",
    "emotion": CKPLUS_DATA_DIR / "Emotion_labels.zip",
    "facs": CKPLUS_DATA_DIR / "FACS_labels.zip",
    "landmarks": CKPLUS_DATA_DIR / "Landmarks.zip",
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
