"""Weakly supervised expression-intensity proxies and smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence

import joblib
import numpy as np

from .constants import PROJECT_ROOT

DEFAULT_INTENSITY_MODEL_PATH = PROJECT_ROOT / "models" / "intensity_rf.pkl"


@dataclass(frozen=True)
class IntensityModelResult:
    value: float
    uncertainty: float
    tree_std: float


class IntensityRegressor:
    """Load the CK+ weak-intensity random forest and its feature contract."""

    def __init__(self, model_path: Optional[Path] = DEFAULT_INTENSITY_MODEL_PATH):
        self.model_path = Path(model_path) if model_path else None
        self.estimator = None
        self.features: Optional[str] = None
        self.weak_label: Optional[str] = None
        if self.model_path and self.model_path.is_file():
            self.load(self.model_path)

    @property
    def available(self) -> bool:
        return self.estimator is not None

    def load(self, path: Optional[Path] = None) -> "IntensityRegressor":
        use_path = Path(path) if path else self.model_path
        if use_path is None or not use_path.is_file():
            raise FileNotFoundError(f"强度模型不存在：{use_path}")
        payload = joblib.load(use_path)
        if isinstance(payload, Mapping):
            self.estimator = payload["estimator"]
            self.features = payload.get("features")
            self.weak_label = payload.get("weak_label")
        else:
            self.estimator = payload
        self.model_path = use_path
        return self

    def predict(self, feature_vector: np.ndarray) -> IntensityModelResult:
        if self.estimator is None:
            raise RuntimeError("强度模型尚未加载")
        vector = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        expected = getattr(self.estimator, "n_features_in_", vector.shape[1])
        if vector.shape[1] != expected:
            raise ValueError(
                f"强度特征维度为 {vector.shape[1]}，模型要求 {expected}"
            )
        tree_predictions = np.asarray(
            [tree.predict(vector)[0] for tree in self.estimator.estimators_],
            dtype=np.float64,
        )
        value = float(np.clip(tree_predictions.mean(), 0.0, 1.0))
        tree_std = float(tree_predictions.std())
        # Map forest disagreement to a simple [0, 1] confidence score.
        uncertainty = float(np.clip(1.0 - 4.0 * tree_std, 0.0, 1.0))
        return IntensityModelResult(value, uncertainty, tree_std)


def sequence_position_weak_label(
    frame_index: int,
    frame_count: int,
    peak_index: Optional[int] = None,
) -> float:
    if frame_count <= 1:
        return 0.0
    peak = frame_count - 1 if peak_index is None else int(peak_index)
    peak = min(max(1, peak), frame_count - 1)
    return float(np.clip(frame_index / float(peak), 0.0, 1.0))


def facs_intensity(
    action_units: Mapping[int, float],
    max_intensity: float = 5.0,
) -> Optional[float]:
    values = [float(value) for value in action_units.values()]
    if not values:
        return None
    return float(
        np.clip(max(values) / max(1.0, float(max_intensity)), 0.0, 1.0)
    )


def probability_intensity(
    probabilities: Mapping[str, float],
) -> Optional[float]:
    values = [float(value) for value in probabilities.values()]
    if not values:
        return None
    return float(np.clip(max(values), 0.0, 1.0))


def geometric_intensity(
    landmarks: np.ndarray,
    neutral_landmarks: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Proxy based on mouth openness relative to eye separation."""
    if landmarks is None or np.asarray(landmarks).shape != (68, 2):
        return None
    points = np.asarray(landmarks, dtype=np.float32)
    interocular = float(
        np.linalg.norm(points[36:42].mean(0) - points[42:48].mean(0))
    )
    scale = max(1.0, interocular)
    current = float(np.linalg.norm(points[62] - points[66])) / scale
    if neutral_landmarks is None:
        reference = 0.02
    else:
        neutral = np.asarray(neutral_landmarks, dtype=np.float32)
        neutral_inter = float(
            np.linalg.norm(neutral[36:42].mean(0) - neutral[42:48].mean(0))
        )
        reference = (
            float(np.linalg.norm(neutral[62] - neutral[66]))
            / max(1.0, neutral_inter)
        )
    delta = max(0.0, current - reference)
    return float(1.0 - np.exp(-8.0 * delta))


def fuse_intensity(
    *,
    probability: Optional[float] = None,
    geometry: Optional[float] = None,
    model: Optional[float] = None,
    probability_weight: float = 0.35,
    geometry_weight: float = 0.25,
    model_weight: float = 0.40,
) -> Optional[float]:
    terms = []
    weights = []
    for value, weight in (
        (probability, probability_weight),
        (geometry, geometry_weight),
        (model, model_weight),
    ):
        if value is not None and np.isfinite(value):
            terms.append(float(value) * float(weight))
            weights.append(float(weight))
    if not terms:
        return None
    return float(np.clip(sum(terms) / sum(weights), 0.0, 1.0))


def smooth_series(
    values: Iterable[Optional[float]],
    window: int = 5,
) -> List[Optional[float]]:
    array = np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )
    if array.size == 0:
        return []
    if array.size == 1 or window <= 1:
        return [
            None if not np.isfinite(value) else float(value)
            for value in array
        ]
    window = min(int(window), array.size)
    result = np.full_like(array, np.nan)
    half = window // 2
    for index in range(array.size):
        start = max(0, index - half)
        end = min(array.size, index + half + 1)
        local = array[start:end]
        finite = local[np.isfinite(local)]
        if finite.size:
            result[index] = float(np.mean(finite))
    return [
        None if not np.isfinite(value) else float(value)
        for value in result
    ]


def pairwise_sorting_consistency(
    prediction: Sequence[Optional[float]],
    target: Sequence[Optional[float]],
) -> Optional[float]:
    pairs = [
        (float(left), float(right))
        for left, right in zip(prediction, target)
        if left is not None and right is not None
    ]
    if len(pairs) < 2:
        return None
    agree = 0
    total = 0
    for index in range(len(pairs)):
        for other in range(index + 1, len(pairs)):
            target_delta = pairs[other][1] - pairs[index][1]
            if abs(target_delta) < 1e-12:
                continue
            predicted_delta = pairs[other][0] - pairs[index][0]
            agree += int(np.sign(target_delta) == np.sign(predicted_delta))
            total += 1
    return None if total == 0 else float(agree / total)
