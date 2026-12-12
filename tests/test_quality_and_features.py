import numpy as np

from src.features import (
    ENHANCED_GEOMETRY_FEATURE_NAMES,
    enhanced_geometry_features,
    extract_feature_vector,
)
from src.quality import apply_gamma, assess_quality


def test_quality_returns_bounded_observable_metrics():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    quality = assess_quality(image, face_box=(40, 20, 60, 80))
    assert 0.0 <= quality["overexposed_ratio"] <= 1.0
    assert quality["laplacian_var"] >= 0.0
    assert quality["quality_level"] in {"高", "中", "低"}
    assert 0.0 <= quality["face_ratio"] <= 1.0


def test_gamma_preserves_shape_and_dtype():
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    corrected = apply_gamma(image, 0.8)
    assert corrected.shape == image.shape
    assert corrected.dtype == np.uint8


def test_hog_lbp_bundle_without_landmarks_is_finite():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    bundle = extract_feature_vector(image, None)
    assert bundle.vector.size > 1000
    assert bundle.geometry_available is False
    assert np.isfinite(bundle.vector).all()


def test_enhanced_geometry_captures_smile_width_and_corner_elevation():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    landmarks = np.zeros((68, 2), dtype=np.float32)
    landmarks[36] = [50, 55]
    landmarks[39] = [70, 55]
    landmarks[42] = [90, 55]
    landmarks[45] = [110, 55]
    landmarks[48] = [40, 110]
    landmarks[51] = [70, 104]
    landmarks[54] = [120, 110]
    landmarks[57] = [70, 116]
    landmarks[62] = [70, 109]
    landmarks[66] = [70, 111]
    landmarks[60:68] = np.array(
        [[45, 109], [55, 111], [65, 112], [75, 112],
         [85, 111], [95, 109], [70, 109], [70, 111]],
        dtype=np.float32,
    )
    landmarks[27:36] = np.array(
        [[80, 65], [78, 75], [75, 85], [72, 92], [74, 94],
         [86, 94], [88, 92], [85, 85], [82, 75]],
        dtype=np.float32,
    )
    landmarks[19:24] = [[45, 40], [55, 38], [65, 38], [75, 40], [82, 43]]
    landmarks[24:29] = [[88, 43], [95, 40], [105, 38], [115, 38], [125, 40]]

    vector, available = enhanced_geometry_features(landmarks)
    bundle = extract_feature_vector(
        image,
        landmarks,
        geometry_mode="enhanced",
    )

    assert available is True
    assert vector.size == len(ENHANCED_GEOMETRY_FEATURE_NAMES)
    assert vector[0] > 0.5
    assert np.isfinite(vector).all()
    assert bundle.geometry_mode == "enhanced"
    assert bundle.geometry_length == len(ENHANCED_GEOMETRY_FEATURE_NAMES)
