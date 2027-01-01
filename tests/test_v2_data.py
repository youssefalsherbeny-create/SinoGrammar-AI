import json

import pytest

from src.v2_data import (
    FCGECDataError,
    apply_reference_operation,
    load_fcgec_file,
    split_by_source_id,
)


def test_switch_operation_uses_documented_character_permutation():
    assert apply_reference_operation("ABCDE", {"Switch": [0, 2, 1, 3, 4]}) == "ACBDE"


def test_delete_operation_removes_character_positions():
    assert apply_reference_operation("ABCDE", {"Delete": [1, 3]}) == "ACE"


def test_insert_operation_inserts_after_documented_position():
    assert apply_reference_operation(
        "ABCDE", {"Insert": [{"pos": 1, "tag": "INS_1", "label": ["F"]}]}
    ) == "ABFCDE"


def test_insert_supports_sentence_start():
    assert apply_reference_operation(
        "中文", {"Insert": [{"pos": -1, "tag": "INS_1", "label": ["我"]}]}
    ) == "我中文"


def test_modify_operation_replaces_character():
    assert apply_reference_operation(
        "ABCDE", {"Modify": [{"pos": 2, "tag": "MOD_1", "label": ["X"]}]}
    ) == "ABXDE"


def test_invalid_switch_is_rejected():
    with pytest.raises(FCGECDataError, match="permutation"):
        apply_reference_operation("ABC", {"Switch": [0, 0, 2]})


def test_mixed_operation_keys_are_rejected_instead_of_guessed():
    with pytest.raises(FCGECDataError, match="exactly one operation"):
        apply_reference_operation("ABC", {"Delete": [0], "Insert": []})


def test_loader_expands_multiple_human_references_and_groups_them(tmp_path):
    path = tmp_path / "tiny.json"
    path.write_text(
        json.dumps(
            {
                "s1": {
                    "sentence": "ABCDE",
                    "operation": [
                        {"Delete": [1]},
                        {"Modify": [{"pos": 2, "tag": "MOD_1", "label": ["X"]}]},
                    ],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    examples = load_fcgec_file(path)
    assert [item.corrected_sentence for item in examples] == ["ACDE", "ABXDE"]
    assert len(split_by_source_id(examples)["s1"]) == 2


def test_loader_rejects_unlabelled_test_data(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"s1": {"sentence": "中文"}}), encoding="utf-8")
    with pytest.raises(FCGECDataError, match="cannot be used"):
        load_fcgec_file(path)
