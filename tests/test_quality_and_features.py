import numpy as np

from src.features import extract_feature_vector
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
