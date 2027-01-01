import numpy as np
import pytest

from src.data import LABELS
from src.v2_neural import _best_thresholds, _threshold_objective, build_neural_pipeline, predict_v2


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


def test_threshold_calibration_returns_four_bounded_values():
    truth = np.array([
        [1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
    ], dtype=np.int8)
    probabilities = np.array([
        [0.9, 0.1, 0.2, 0.1], [0.8, 0.7, 0.1, 0.2],
        [0.2, 0.8, 0.9, 0.1], [0.1, 0.2, 0.8, 0.9],
    ])
    thresholds = _best_thresholds(truth, probabilities)
    assert len(thresholds) == len(LABELS)
    assert all(0.20 <= threshold <= 0.80 for threshold in thresholds)



def test_threshold_objective_discourages_excess_positive_labels():
    truth = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)
    probabilities = np.array([[0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.2, 0.2]])
    accurate = _threshold_objective(truth, probabilities, np.array([0.5, 0.5]))
    overpredicting = _threshold_objective(truth, probabilities, np.array([0.1, 0.1]))
    assert accurate > overpredicting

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
