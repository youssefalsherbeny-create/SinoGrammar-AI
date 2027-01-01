"""Smoke tests for import-safe app helpers and entrypoint behavior."""

import ast
from pathlib import Path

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


def test_app_has_exactly_one_script_entrypoint():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    module = ast.parse(app_path.read_text(encoding="utf-8"))
    guards = [
        node
        for node in module.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == "__main__"
    ]
    assert len(guards) == 1
    main_calls = [
        node
        for node in ast.walk(guards[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "main"
    ]
    assert len(main_calls) == 1
