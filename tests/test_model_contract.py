import json

import numpy as np
import pytest

from src.app_service import analyze_image, service_info
from src.ckplus import load_ckplus_catalog, read_ckplus_image


def test_trained_models_and_web_contract():
    info = service_info()
    if info["expression_model"] == "not_trained":
        pytest.skip("expression model has not been generated")
    if info["intensity_model"] == "not_trained":
        pytest.skip("intensity model has not been generated")

    sequences = load_ckplus_catalog().expressed_sequences()
    sequence = next(
        (
            item
            for item in sequences
            if item.subject == "S005" and item.sequence == "001"
        ),
        sequences[0],
    )
    image = read_ckplus_image(sequence, sequence.frame_count - 1)
    result = analyze_image(image)
    payload = json.dumps(
        {
            "prediction": result["prediction"],
            "intensity": result["intensity"],
            "quality": result["quality"],
            "reliability": result["reliability"],
            "meta": result["meta"],
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    assert payload
    assert abs(sum(result["prediction"]["probabilities"].values()) - 1.0) < 1e-9
    prediction = result["prediction"]
    assert prediction["label"] == prediction["top_label"]
    assert prediction["label"] in prediction["probabilities"]
    assert prediction["label"] != "uncertain"
    assert prediction["uncertain"] is (
        prediction["confidence"] < 0.40
    )
    assert prediction["classification_status"] == (
        "uncertain" if prediction["uncertain"] else "confident"
    )
    assert 0.0 <= float(result["intensity"]["value"]) <= 1.0
    assert result["visuals"]["aligned_face"].shape == (160, 160, 3)
    assert float(np.std(result["visuals"]["aligned_face"])) >= 1.0
    assert result["meta"]["alignment_method"] in {
        "eye_similarity",
        "box_fallback",
    }
    assert result["meta"]["classifier_status"] == "loaded"
    assert result["meta"]["intensity_model_status"] == "loaded"
