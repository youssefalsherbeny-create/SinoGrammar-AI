import numpy as np
import pytest

from src.model import build_pipeline, calculate_metrics, normalize_chinese_text


def test_character_pipeline_fits_and_returns_four_labels():
    sentences = [
        "我 今天 去 學校",
        "他 明天 去 公園",
        "我們 喜歡 學習 中文",
        "她 喜歡 看 書",
        "我 去 學校",
        "他 看 電影",
        "今天 天氣 很 好",
        "我們 去 商店",
    ]
    labels = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    model = build_pipeline("char")
    model.fit(sentences, labels)
    prediction = model.predict(["我 喜歡 中文"])
    assert prediction.shape == (1, 4)
    assert set(np.unique(prediction)).issubset({0, 1})


def test_character_vectorizer_ignores_all_whitespace():
    vectorizer = build_pipeline("char").named_steps["tfidf"]
    features = vectorizer.fit_transform(
        ["我 喜歡 中文", "我喜歡中文", "我\u3000喜歡\t中文"]
    )
    assert (features[0] != features[1]).nnz == 0
    assert (features[1] != features[2]).nnz == 0


def test_normalization_removes_unicode_whitespace():
    assert normalize_chinese_text(" 我\u3000喜歡\t中文\n ") == "我喜歡中文"


def test_unknown_analyzer_is_rejected():
    with pytest.raises(ValueError, match="analyzer"):
        build_pipeline("unknown")


def test_metrics_include_all_four_labels():
    truth = np.array([[1, 0, 0, 0], [0, 1, 1, 0]])
    predicted = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
    metrics = calculate_metrics(truth, predicted)
    assert set(metrics["per_class_f1"]) == {"M", "R", "S", "W"}
    assert metrics["samples"] == 2
    assert 0 <= metrics["micro_f1"] <= 1
