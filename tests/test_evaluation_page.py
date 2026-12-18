from web.pages.evaluation_page import (
    _intensity_metric_items,
    _load_intensity_overview,
)


def test_intensity_summary_maps_all_good_requirement_metrics():
    payload = {
        "finite_spearman_count": 35,
        "sequence_count": 35,
        "mean_spearman": 0.6536785651079104,
        "median_spearman": 0.8823529411764706,
        "min_spearman": -1.0,
        "max_spearman": 1.0,
        "mean_pairwise_consistency": 0.783060145788985,
    }

    metrics = {label: value for label, value, _ in _intensity_metric_items(payload)}

    assert metrics["有效测试序列"] == "35 / 35"
    assert metrics["平均 Spearman"] == "0.65368"
    assert metrics["中位数 Spearman"] == "0.88235"
    assert metrics["最差序列"] == "-1"
    assert metrics["最好序列"] == "1"
    assert metrics["成对排序一致率"] == "0.78306"


def test_intensity_overview_combines_summary_and_sequence_details():
    payload = _load_intensity_overview()

    assert payload is not None
    assert payload["finite_spearman_count"] == 35
    assert payload["sequence_count"] == 35
    assert len(payload["sequences"]) == 35
    assert payload["target"] == (
        "weak sequence-position proxy, not measured AU intensity"
    )


def test_non_intensity_payload_has_no_intensity_cards():
    assert _intensity_metric_items({"accuracy": 0.94, "macro_f1": 0.91}) == []
