import numpy as np
from src.model import build_pipeline


def test_character_pipeline_fits_and_returns_four_labels():
    sentences = ["我 今天 去 學校", "他 明天 去 公園", "我們 喜歡 學習 中文", "她 喜歡 看 書",
                 "我 去 學校", "他 看 電影", "今天 天氣 很 好", "我們 去 商店"]
    labels = np.array([[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1],
                       [1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]])
    model = build_pipeline("char")
    model.fit(sentences, labels)
    prediction = model.predict(["我 喜歡 中文"])
    assert prediction.shape == (1, 4)
    assert set(np.unique(prediction)).issubset({0, 1})


def test_character_vectorizer_ignores_whitespace():
    vectorizer = build_pipeline("char").named_steps["tfidf"]
    features = vectorizer.fit_transform(["我 喜歡 中文", "我喜歡中文"])
    assert (features[0] != features[1]).nnz == 0
