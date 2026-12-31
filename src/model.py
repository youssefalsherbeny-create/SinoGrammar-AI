"""Leakage-safe training, evaluation, and persistence for SinoGrammar AI."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import LABELS, load_all_folds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "sinogrammar_model.joblib"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"
MODEL_RELEASE_BASE_URL = (
    "https://github.com/youssefalsherbeny-create/SinoGrammar-AI/"
    "releases/download/sinogrammar-model-v1"
)


def normalize_chinese_text(text: str) -> str:
    """Remove whitespace so segmented corpus and normal user input align."""
    return "".join(text.split())


def build_pipeline(analyzer: str = "char") -> Pipeline:
    """Build the selected TF-IDF + one-vs-rest Linear SVM pipeline."""
    if analyzer == "char":
        vectorizer = TfidfVectorizer(
            analyzer="char",
            preprocessor=normalize_chinese_text,
            ngram_range=(1, 3),
            min_df=2,
            sublinear_tf=True,
        )
    elif analyzer == "word":
        vectorizer = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
    else:
        raise ValueError("analyzer must be 'char' or 'word'")

    classifier = OneVsRestClassifier(
        LinearSVC(class_weight="balanced", random_state=42)
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate multi-label metrics with stable zero-division handling."""
    per_class = {
        label: float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0))
        for index, label in enumerate(LABELS)
    }
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": per_class,
        "samples": int(len(y_true)),
    }


def evaluate_five_fold(
    analyzer: str = "char",
    data_dir: Path | None = None,
) -> dict:
    """Evaluate on all official folds without fitting features on held-out data."""
    folds = load_all_folds(data_dir)
    actual: list[np.ndarray] = []
    predicted: list[np.ndarray] = []

    for test_index, test_fold in enumerate(folds):
        train_folds = [
            fold for index, fold in enumerate(folds) if index != test_index
        ]
        train = pd.concat(train_folds, ignore_index=True)
        pipeline = build_pipeline(analyzer)
        pipeline.fit(
            train["sentence"].tolist(),
            train[LABELS].to_numpy(dtype=int),
        )
        predicted.append(
            np.asarray(
                pipeline.predict(test_fold["sentence"].tolist()),
                dtype=int,
            )
        )
        actual.append(test_fold[LABELS].to_numpy(dtype=int))

    return calculate_metrics(np.vstack(actual), np.vstack(predicted))


def train_final_model(data_dir: Path | None = None) -> dict:
    """Evaluate both feature types, then fit and save the primary model."""
    folds = load_all_folds(data_dir)
    dataset = pd.concat(folds, ignore_index=True)
    character_metrics = evaluate_five_fold("char", data_dir)
    word_metrics = evaluate_five_fold("word", data_dir)

    model = build_pipeline("char")
    model.fit(
        dataset["sentence"].tolist(),
        dataset[LABELS].to_numpy(dtype=int),
    )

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
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "cross_validation": {
            "method": "Five official folds; TF-IDF fitted separately within each training fold",
            "character_ngrams": character_metrics,
            "word_ngrams": word_metrics,
        },
        "limitations": [
            "Every CMLGED example has at least one annotated error type; there is no clean-sentence class.",
            "Zero predicted labels do not prove that a sentence is correct.",
            "The corpus contains Traditional Chinese learner writing from a Taiwanese context.",
            "The model predicts error categories only; it does not locate or correct exact error spans.",
        ],
    }
    METRICS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def _download_pretrained_model() -> None:
    """Download the CI-published model and verify its SHA-256 checksum."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_url = f"{MODEL_RELEASE_BASE_URL}/sinogrammar_model.joblib"
    checksum_url = f"{MODEL_RELEASE_BASE_URL}/sinogrammar_model.joblib.sha256"
    request_headers = {"User-Agent": "SinoGrammar-AI/1.0"}
    temporary_path: Path | None = None

    try:
        with urlopen(Request(model_url, headers=request_headers), timeout=90) as response:
            model_bytes = response.read()
        with urlopen(
            Request(checksum_url, headers=request_headers),
            timeout=30,
        ) as response:
            expected_checksum = response.read().decode("utf-8").split()[0]

        actual_checksum = hashlib.sha256(model_bytes).hexdigest()
        if not hmac.compare_digest(actual_checksum, expected_checksum):
            raise ValueError("The downloaded model checksum does not match.")

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=MODEL_PATH.parent,
            prefix=".sinogrammar-model.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(model_bytes)
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, MODEL_PATH)
    except Exception as exc:
        raise FileNotFoundError(
            "The pretrained model could not be downloaded. Confirm that the "
            "GitHub Release 'sinogrammar-model-v1' contains the model and "
            "SHA-256 checksum assets, or train locally with the documented commands."
        ) from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_trained_model():
    """Load the local model or fetch the checksum-verified public release asset."""
    if not MODEL_PATH.exists():
        _download_pretrained_model()
    return joblib.load(MODEL_PATH)
