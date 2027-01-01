import hashlib

import joblib
import numpy as np
import pytest

from src.data import LABELS
from src.v2_neural import (
    _calibrated_thresholds,
    _grouped_validation_split,
    build_neural_pipeline,
    load_v2_artifact,
    predict_v2,
)


def test_neural_pipeline_fits_and_predicts_four_labels():
    sentences = [
        "我 今天 去 學校", "他 明天 去 公園", "我們 喜歡 學習 中文",
        "她 喜歡 看 書", "我 去 學校", "他 看 電影",
        "今天 天氣 很 好", "我們 去 商店", "我 今天 喜歡 中文",
        "她 明天 看 書", "他 今天 去 學校", "我們 喜歡 公園",
    ]
    labels = np.array([
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1],
    ], dtype=np.int8)
    model = build_neural_pipeline(max_features=500, max_iter=12)
    model.fit(sentences, labels)
    scores = model.predict_proba(["我 喜歡 中文"])
    assert scores.shape == (1, 4)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_calibrated_thresholds_return_bounded_values():
    truth = np.array([
        [1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
    ], dtype=np.int8)
    probabilities = np.array([
        [0.9, 0.1, 0.2, 0.1], [0.8, 0.7, 0.1, 0.2],
        [0.2, 0.8, 0.9, 0.1], [0.1, 0.2, 0.8, 0.9],
        [0.7, 0.2, 0.3, 0.1], [0.2, 0.6, 0.2, 0.2],
        [0.2, 0.2, 0.7, 0.2], [0.1, 0.2, 0.2, 0.7],
    ])
    thresholds = _calibrated_thresholds(truth, probabilities)
    assert len(thresholds) == len(LABELS)
    assert all(0.10 <= threshold <= 0.95 for threshold in thresholds)


def test_calibration_split_keeps_duplicate_sentences_in_one_partition():
    sentences = [
        "我 喜歡 中文", "他 去 學校", "我 喜歡 中文", "她 看 書",
        "他 去 學校", "我們 學習 中文", "今天 天氣 好", "她 看 書",
        "我們 學習 中文", "我 去 商店", "今天 天氣 好", "他 看 電影",
        "我 去 商店", "她 喜歡 音樂", "他 看 電影", "她 喜歡 音樂",
    ]
    labels = np.tile(np.array([[1, 0, 0, 0]], dtype=np.int8), (len(sentences), 1))
    x_train, x_valid, _, _ = _grouped_validation_split(
        sentences, labels, random_state=42,
    )
    assert set(map("".join, [s.split() for s in x_train])).isdisjoint(
        set(map("".join, [s.split() for s in x_valid]))
    )


def test_predict_v2_returns_categories_and_raw_scores():
    class StubModel:
        def predict_proba(self, rows):
            return np.array([[0.8, 0.1, 0.7, 0.2]])
    artifact = {
        "model": StubModel(), "labels": list(LABELS),
        "thresholds": [0.5] * 4, "architecture": "test", "version": "test",
    }
    result = predict_v2(artifact, ["我喜欢中文"])[0]
    assert result["labels"] == ["M", "S"]
    assert set(result["scores"]) == set(LABELS)


def test_predict_v2_rejects_empty_input():
    artifact = {
        "model": None, "labels": list(LABELS), "thresholds": [0.5] * 4,
        "architecture": "test", "version": "test",
    }
    with pytest.raises(ValueError, match="non-empty"):
        predict_v2(artifact, [""])



def test_model_loader_requires_checksum_before_deserialization(tmp_path):
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"not-a-model")
    with pytest.raises(ValueError, match="checksum file is missing"):
        load_v2_artifact(model_path)


def test_model_loader_rejects_checksum_mismatch_before_deserialization(tmp_path):
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"not-a-model")
    model_path.with_suffix(".joblib.sha256").write_text(
        "0" * 64 + "  model.joblib\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checksum does not match"):
        load_v2_artifact(model_path)



def test_model_loader_accepts_a_valid_checksum(tmp_path):
    model_path = tmp_path / "model.joblib"
    artifact = {
        "model": object(),
        "labels": list(LABELS),
        "thresholds": [0.5] * len(LABELS),
        "architecture": "test model",
        "version": "test",
    }
    joblib.dump(artifact, model_path)
    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_path.with_suffix(".joblib.sha256").write_text(
        f"{checksum}  {model_path.name}\n", encoding="utf-8",
    )
    loaded = load_v2_artifact(model_path)
    assert loaded["labels"] == LABELS
