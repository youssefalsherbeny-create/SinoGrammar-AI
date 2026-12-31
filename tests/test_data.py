from pathlib import Path

import pandas as pd
import pytest

from src.data import DatasetError, LABELS, load_fold


def test_valid_multilabel_csv_is_loaded(tmp_path: Path):
    path = tmp_path / "fold.csv"
    pd.DataFrame(
        [
            {"id": "0001", "sentence": "我 喜歡 中文", "M": 1, "R": 0, "S": 1, "W": 0},
            {"id": "0002", "sentence": "他 今天 去 學校", "M": 0, "R": 1, "S": 0, "W": 0},
        ]
    ).to_csv(path, index=False)
    frame = load_fold(path)
    assert list(frame.columns) == ["id", "sentence", *LABELS]
    assert frame.loc[0, "id"] == "0001"


def test_zero_label_row_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(
        [{"id": "1", "sentence": "中文句子", "M": 0, "R": 0, "S": 0, "W": 0}]
    ).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="no annotated"):
        load_fold(path)


def test_invalid_label_value_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(
        [{"id": "1", "sentence": "中文句子", "M": 2, "R": 0, "S": 0, "W": 0}]
    ).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="expected 0 or 1"):
        load_fold(path)


def test_empty_sentence_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(
        [{"id": "1", "sentence": " ", "M": 1, "R": 0, "S": 0, "W": 0}]
    ).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="empty sentences"):
        load_fold(path)


def test_missing_required_column_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([{"id": "1", "sentence": "中文句子", "M": 1}]).to_csv(
        path, index=False
    )
    with pytest.raises(DatasetError, match="missing columns"):
        load_fold(path)
