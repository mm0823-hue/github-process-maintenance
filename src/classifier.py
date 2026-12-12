"""HOG+LBP+geometry feature bundle with an SVM probability classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import joblib
import numpy as np
from sklearn.svm import SVC

from .constants import EMOTION_CLASSES, PROJECT_ROOT
from .features import extract_feature_vector

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "expression_svm.pkl"


@dataclass(frozen=True)
class ExpressionPrediction:
    label: str
    top_label: str
    confidence: float
    probabilities: Dict[str, float]
    uncertain: bool
    classification_status: str
    classification_status_zh: str

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "top_label": self.top_label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "uncertain": self.uncertain,
            "classification_status": self.classification_status,
            "classification_status_zh": self.classification_status_zh,
        }


class ExpressionClassifier:
    def __init__(
        self,
        model_path: Optional[Path] = DEFAULT_MODEL_PATH,
        uncertainty_threshold: float = 0.40,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.estimator: Optional[SVC] = None
        self.classes: Sequence[str] = EMOTION_CLASSES
        self.metadata: Dict[str, object] = {}
        self.feature_mode = "all"
        self.geometry_mode = "basic"
        self.image_size = 128
        self.hog_orientations = 9
        self.hog_pixels_per_cell = (8, 8)
        self.hog_cells_per_block = (2, 2)
        if self.model_path and self.model_path.is_file():
            self.load(self.model_path)

    @property
    def available(self) -> bool:
        return self.estimator is not None

    def load(self, path: Optional[Path] = None) -> "ExpressionClassifier":
        use_path = Path(path) if path else self.model_path
        if use_path is None or not use_path.is_file():
            raise FileNotFoundError(f"分类模型不存在：{use_path}")
        payload = joblib.load(use_path)
        if isinstance(payload, Mapping):
            self.estimator = payload["estimator"]
            self.classes = tuple(payload.get("classes", self.estimator.classes_))
            self.metadata = dict(payload.get("metadata", {}))
            self.feature_mode = str(self.metadata.get("feature_mode", "all"))
            self._load_feature_config(self.metadata)
        else:
            self.estimator = payload
            self.classes = tuple(payload.classes_)
            self.metadata = {}
            self.feature_mode = "all"
            self._load_feature_config(self.metadata)
        self.model_path = use_path
        return self

    def train(
        self,
        features: np.ndarray,
        labels: Sequence[str],
        seed: int = 42,
        c_value: float = 5.0,
    ) -> "ExpressionClassifier":
        estimator = SVC(
            C=float(c_value),
            kernel="rbf",
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=seed,
            cache_size=1024,
        )
        estimator.fit(np.asarray(features), np.asarray(labels))
        self.estimator = estimator
        self.classes = tuple(estimator.classes_)
        self.metadata = {
            "feature": "HOG + LBP + geometry",
            "feature_mode": "all",
            "geometry_mode": "basic",
            "image_size": 128,
            "hog": {
                "orientations": 9,
                "pixels_per_cell": [8, 8],
                "cells_per_block": [2, 2],
            },
            "kernel": "rbf",
            "C": float(c_value),
            "seed": seed,
        }
        return self

    def predict(
        self,
        aligned_face_rgb: np.ndarray,
        landmarks: Optional[np.ndarray],
        face_box: Optional[Sequence[float]] = None,
    ) -> Optional[ExpressionPrediction]:
        if self.estimator is None:
            return None
        bundle = self.extract_feature_bundle(
            aligned_face_rgb,
            landmarks,
            face_box=face_box,
        )
        return self.predict_features(
            self.prepare_feature_vector(bundle)
        )

    def extract_feature_bundle(
        self,
        aligned_face_rgb: np.ndarray,
        landmarks: Optional[np.ndarray],
        face_box: Optional[Sequence[float]] = None,
    ):
        return extract_feature_vector(
            aligned_face_rgb,
            landmarks,
            face_box=face_box,
            include_lbp=True,
            include_geometry=True,
            image_size=self.image_size,
            hog_orientations=self.hog_orientations,
            hog_pixels_per_cell=self.hog_pixels_per_cell,
            hog_cells_per_block=self.hog_cells_per_block,
            geometry_mode=self.geometry_mode,
        )

    def prepare_feature_vector(self, bundle) -> np.ndarray:
        """Select the feature subset recorded by the loaded model."""
        vector = bundle.vector
        if self.feature_mode == "hog":
            vector = vector[: bundle.hog_length]
        elif self.feature_mode == "hog_geometry":
            geometry_start = bundle.hog_length + bundle.lbp_length
            vector = np.concatenate(
                [
                    vector[: bundle.hog_length],
                    vector[geometry_start:],
                ]
            )
        elif self.feature_mode != "all":
            raise ValueError(f"未知特征模式：{self.feature_mode}")
        return np.asarray(vector, dtype=np.float32)

    def _load_feature_config(self, metadata: Mapping) -> None:
        self.geometry_mode = str(metadata.get("geometry_mode", "basic"))
        self.image_size = int(metadata.get("image_size", 128))
        hog_config = metadata.get("hog", {})
        if not isinstance(hog_config, Mapping):
            hog_config = {}
        self.hog_orientations = int(hog_config.get("orientations", 9))
        self.hog_pixels_per_cell = tuple(
            int(value)
            for value in hog_config.get("pixels_per_cell", (8, 8))
        )
        self.hog_cells_per_block = tuple(
            int(value)
            for value in hog_config.get("cells_per_block", (2, 2))
        )

    def predict_features(
        self,
        feature_vector: np.ndarray,
    ) -> ExpressionPrediction:
        if self.estimator is None:
            raise RuntimeError("分类器模型尚未加载")
        vector = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        probabilities_array = self.estimator.predict_proba(vector)[0]
        probability_map = {
            str(label): float(probability)
            for label, probability in zip(
                self.estimator.classes_,
                probabilities_array,
            )
        }
        ordered = {
            label: float(probability_map.get(label, 0.0))
            for label in EMOTION_CLASSES
        }
        label = max(ordered, key=ordered.get)
        confidence = float(ordered[label])
        uncertain = confidence < self.uncertainty_threshold
        return ExpressionPrediction(
            label=label,
            top_label=label,
            confidence=confidence,
            probabilities=ordered,
            uncertain=uncertain,
            classification_status="uncertain" if uncertain else "confident",
            classification_status_zh="不确定" if uncertain else "可信",
        )

    def save(self, path: Optional[Path] = None) -> Path:
        if self.estimator is None:
            raise RuntimeError("没有可保存的分类器")
        use_path = Path(path) if path else self.model_path
        if use_path is None:
            raise ValueError("未指定模型保存路径")
        use_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": 1,
                "estimator": self.estimator,
                "classes": list(self.classes),
                "metadata": self.metadata,
            },
            use_path,
        )
        self.model_path = use_path
        return use_path
