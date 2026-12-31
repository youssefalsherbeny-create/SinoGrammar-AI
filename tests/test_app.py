"""Smoke tests for import-safe app metric formatting."""

from app import format_metric, format_per_class_f1


def test_metric_values_render_to_three_decimals():
    assert format_metric(0.5276336204590445) == "0.528"
    assert format_metric(0.3684504941264218) == "0.368"
    assert format_metric(0.6166076926611829) == "0.617"
    assert format_metric(0.16925465838509315) == "0.169"


def test_per_class_table_values_match_readme():
    scores = {
        "M": 0.5276336204590445,
        "R": 0.3684504941264218,
        "S": 0.6166076926611829,
        "W": 0.16925465838509315,
    }
    assert format_per_class_f1(scores) == {
        "M": "0.528",
        "R": "0.368",
        "S": "0.617",
        "W": "0.169",
    }
