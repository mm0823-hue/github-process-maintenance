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

    sequence = load_ckplus_catalog().expressed_sequences()[0]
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
    assert 0.0 <= float(result["intensity"]["value"]) <= 1.0
    assert result["visuals"]["aligned_face"].shape == (160, 160, 3)
    assert result["meta"]["classifier_status"] == "loaded"
    assert result["meta"]["intensity_model_status"] == "loaded"
