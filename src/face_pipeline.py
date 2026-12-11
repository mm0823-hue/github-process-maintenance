"""dlib HOG+SVM face detection and regression-tree 68-point landmarks."""

from __future__ import annotations

import site
import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .constants import PROJECT_ROOT
from .io_utils import ensure_rgb_uint8


@dataclass(frozen=True)
class FaceGeometry:
    box: Tuple[int, int, int, int]
    landmarks: Optional[np.ndarray]
    detection_source: str
    landmark_source: str
    roll_deg: Optional[float] = None

    def as_dict(self) -> dict:
        return {
            "box": list(self.box),
            "landmarks_available": self.landmarks is not None,
            "detection_source": self.detection_source,
            "landmark_source": self.landmark_source,
            "roll_deg": self.roll_deg,
        }


def find_shape_predictor_model() -> Optional[Path]:
    candidates = [
        PROJECT_ROOT / "models" / "shape_predictor_68_face_landmarks.dat",
    ]
    for site_dir in site.getsitepackages():
        candidates.append(
            Path(site_dir)
            / "face_recognition_models"
            / "models"
            / "shape_predictor_68_face_landmarks.dat"
        )
    candidates.append(
        Path(site.getusersitepackages())
        / "face_recognition_models"
        / "models"
        / "shape_predictor_68_face_landmarks.dat"
    )
    return next((path for path in candidates if path.is_file()), None)


def windows_short_path(path: Path) -> str:
    """Return an ASCII-compatible short path for dlib/OpenCV on Windows."""
    text = str(Path(path).resolve())
    if len(text) < 248 and text.isascii():
        return text
    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(
        text,
        buffer,
        len(buffer),
    )
    if length:
        return buffer.value
    return text


class DlibFacePipeline:
    """Wrapper around dlib's HOG detector and shape predictor."""

    def __init__(
        self,
        predictor_path: Optional[Path] = None,
        detector_upsample: int = 1,
    ) -> None:
        import dlib

        self.dlib = dlib
        self.detector = dlib.get_frontal_face_detector()
        self.predictor_path = (
            Path(predictor_path)
            if predictor_path
            else find_shape_predictor_model()
        )
        self.predictor = (
            dlib.shape_predictor(windows_short_path(self.predictor_path))
            if self.predictor_path is not None
            else None
        )
        self.detector_upsample = max(0, int(detector_upsample))
        cascade_path = (
            Path(cv2.data.haarcascades)
            / "haarcascade_frontalface_default.xml"
        )
        self.haar = cv2.CascadeClassifier(windows_short_path(cascade_path))

    def analyze(
        self,
        image_rgb: np.ndarray,
        ground_truth_landmarks: Optional[np.ndarray] = None,
    ) -> FaceGeometry:
        image = ensure_rgb_uint8(image_rgb)
        rectangle, detection_source = self._detect(image)
        if rectangle is None:
            raise ValueError("未检测到人脸")
        box = (
            int(rectangle.left()),
            int(rectangle.top()),
            int(rectangle.width()),
            int(rectangle.height()),
        )

        landmarks = None
        landmark_source = "unavailable"
        if ground_truth_landmarks is not None:
            landmarks = np.asarray(ground_truth_landmarks, dtype=np.float32)
            landmark_source = "CK+ supplied 68-point annotation"
        elif self.predictor is not None:
            shape = self.predictor(image, rectangle)
            landmarks = np.asarray(
                [
                    (shape.part(index).x, shape.part(index).y)
                    for index in range(68)
                ],
                dtype=np.float32,
            )
            landmark_source = "dlib 68-point regression-tree predictor"

        roll = None
        if landmarks is not None:
            left_eye = landmarks[36:42].mean(axis=0)
            right_eye = landmarks[42:48].mean(axis=0)
            delta = right_eye - left_eye
            roll = float(
                np.degrees(np.arctan2(float(delta[1]), float(delta[0])))
            )
        return FaceGeometry(
            box=box,
            landmarks=landmarks,
            detection_source=detection_source,
            landmark_source=landmark_source,
            roll_deg=roll,
        )

    def _detect(self, image_rgb: np.ndarray):
        rectangles = self.detector.run(
            image_rgb,
            self.detector_upsample,
            0,
        )[0]
        if rectangles:
            rectangle = max(
                rectangles,
                key=lambda item: item.width() * item.height(),
            )
            return rectangle, "dlib HOG+SVM"

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        faces = self.haar.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(48, 48),
        )
        if len(faces) == 0:
            return None, "unavailable"
        x, y, width, height = max(
            faces,
            key=lambda item: int(item[2]) * int(item[3]),
        )
        rect = self.dlib.rectangle(
            int(x),
            int(y),
            int(x + width),
            int(y + height),
        )
        return rect, "OpenCV Haar fallback"


def draw_face_box(
    image_rgb: np.ndarray,
    box: Sequence[int],
    label: Optional[str] = None,
) -> np.ndarray:
    output = image_rgb.copy()
    x, y, width, height = [int(value) for value in box[:4]]
    cv2.rectangle(output, (x, y), (x + width, y + height), (40, 220, 80), 2)
    if label:
        cv2.putText(
            output,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 220, 80),
            1,
            cv2.LINE_AA,
        )
    return output


def draw_landmarks(
    image_rgb: np.ndarray,
    landmarks: Optional[np.ndarray],
    box: Optional[Sequence[int]] = None,
) -> np.ndarray:
    output = draw_face_box(image_rgb, box) if box is not None else image_rgb.copy()
    if landmarks is None:
        return output
    for index, (x, y) in enumerate(np.asarray(landmarks, dtype=np.float32)):
        color = (255, 80, 40) if 48 <= index <= 67 else (40, 180, 255)
        cv2.circle(
            output,
            (int(round(x)), int(round(y))),
            2,
            color,
            -1,
            cv2.LINE_AA,
        )
    return output
