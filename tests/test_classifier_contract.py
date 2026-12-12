import numpy as np
import pytest

from src.classifier import DEFAULT_MODEL_PATH, ExpressionClassifier


class _LowConfidenceEstimator:
    classes_ = np.array(
        ["anger", "contempt", "disgust", "fear", "happy", "sad", "surprise"]
    )

    def predict_proba(self, features):
        return np.array(
            [[0.21, 0.08, 0.19, 0.09, 0.17, 0.10, 0.16]],
            dtype=np.float64,
        )


def test_low_confidence_keeps_top_class_and_separates_status():
    classifier = ExpressionClassifier(model_path=None)
    classifier.estimator = _LowConfidenceEstimator()

    prediction = classifier.predict_features(np.zeros(8, dtype=np.float32))

    assert prediction.label == "anger"
    assert prediction.top_label == "anger"
    assert prediction.confidence == 0.21
    assert prediction.uncertain is True
    assert prediction.classification_status == "uncertain"
    assert prediction.classification_status_zh == "不确定"
    assert abs(sum(prediction.probabilities.values()) - 1.0) < 1e-9


def test_deployed_model_records_runtime_domain_feature_configuration():
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("expression model has not been generated")

    classifier = ExpressionClassifier()

    assert classifier.metadata.get("training_domain") == (
        "CK+ dlib 68-point runtime alignment"
    )
    assert classifier.geometry_mode == "enhanced"
    assert classifier.image_size == 160
    assert classifier.hog_pixels_per_cell == (16, 16)
    assert classifier.feature_mode == "hog_geometry"
