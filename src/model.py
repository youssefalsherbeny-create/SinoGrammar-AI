"""Leakage-safe training and evaluation for SinoGrammar AI."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from src.data import LABELS, load_all_folds

MODEL_PATH = Path("artifacts/sinogrammar_model.joblib")
METRICS_PATH = Path("artifacts/metrics.json")


def normalize_chinese_text(text: str) -> str:
    """Remove whitespace so segmented corpus text matches ordinary user input."""
    return "".join(text.split())


def build_pipeline(analyzer: str = "char") -> Pipeline:
    if analyzer == "char":
        vectorizer = TfidfVectorizer(
            analyzer="char",
            preprocessor=normalize_chinese_text,
            ngram_range=(1, 3),
            min_df=2,
            sublinear_tf=True,
        )
    elif analyzer == "word":
        vectorizer = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\\b\\w+\\b", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    else:
        raise ValueError("analyzer must be 'char' or 'word'")
    classifier = OneVsRestClassifier(LinearSVC(class_weight="balanced", random_state=42))
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per_class = {
        label: float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0))
        for i, label in enumerate(LABELS)
    }
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": per_class,
        "samples": int(len(y_true)),
    }


def evaluate_five_fold(analyzer: str = "char", data_dir: Path = Path("data/raw")) -> dict:
    folds = load_all_folds(data_dir)
    actual, predicted = [], []
    for test_index in range(5):
        train = pd.concat([fold for i, fold in enumerate(folds) if i != test_index], ignore_index=True)
        test = folds[test_index]
        pipeline = build_pipeline(analyzer)
        pipeline.fit(train["sentence"].tolist(), train[LABELS].to_numpy(dtype=int))
        predicted.append(np.asarray(pipeline.predict(test["sentence"].tolist()), dtype=int))
        actual.append(test[LABELS].to_numpy(dtype=int))
    return calculate_metrics(np.vstack(actual), np.vstack(predicted))


def train_final_model(data_dir: Path = Path("data/raw")) -> dict:
    folds = load_all_folds(data_dir)
    dataset = pd.concat(folds, ignore_index=True)
    char_metrics = evaluate_five_fold("char", data_dir)
    word_metrics = evaluate_five_fold("word", data_dir)
    model = build_pipeline("char")
    model.fit(dataset["sentence"].tolist(), dataset[LABELS].to_numpy(dtype=int))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    results = {
        "project": "SinoGrammar AI",
        "dataset": "CMLGED",
        "dataset_rows": int(len(dataset)),
        "labels": LABELS,
        "primary_features": "Character TF-IDF n-grams (1, 3), with whitespace normalization",
        "classifier": "OneVsRest LinearSVC with balanced class weights",
        "decision_rule": "LinearSVC default decision threshold; scores are not probabilities",
        "cross_validation": {
            "method": "Five official folds; TF-IDF is fitted separately inside each training fold",
            "character_ngrams": char_metrics,
            "word_ngrams": word_metrics,
        },
        "limitations": [
            "Every CMLGED example has at least one annotated error type; there is no clean-sentence class.",
            "Zero predicted labels do not prove that a sentence is correct.",
            "The corpus contains Traditional Chinese learner writing from a Taiwanese context.",
            "The model predicts error categories only; it does not locate or correct exact error spans."
        ]
    }
    METRICS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run python scripts/train_model.py first.")
    return joblib.load(MODEL_PATH)
