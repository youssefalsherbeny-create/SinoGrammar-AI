"""Lightweight neural multi-label classifier for SinoGrammar AI v2."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.data import LABELS, load_all_folds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "v2"
V2_MODEL_PATH = V2_ARTIFACT_DIR / "sinogrammar_neural_v2.joblib"
V2_METRICS_PATH = V2_ARTIFACT_DIR / "metrics.json"


def normalize_v2_text(text: str) -> str:
    """Normalize whitespace while preserving Chinese characters."""
    return "".join(str(text).split())


def build_neural_pipeline(
    *, max_features: int = 20_000, hidden_units: int = 64,
    max_iter: int = 80, random_state: int = 42,
) -> Pipeline:
    """Build character n-gram features plus a compact learned neural network."""
    if max_features < 100 or hidden_units < 8 or max_iter < 1:
        raise ValueError("Model size and training parameters are outside safe bounds.")
    vectorizer = TfidfVectorizer(
        analyzer="char", preprocessor=normalize_v2_text,
        ngram_range=(1, 3), min_df=2, max_features=max_features,
        sublinear_tf=True, dtype=np.float32,
    )
    network = MLPClassifier(
        hidden_layer_sizes=(hidden_units,), activation="relu", solver="adam",
        alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
        max_iter=max_iter, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=8, random_state=random_state, tol=1e-4,
    )
    return Pipeline([("tfidf", vectorizer), ("neural", network)])


def _threshold_objective(
    y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray,
) -> float:
    """Balance micro-F1, macro-F1, and exact-set accuracy during calibration."""
    predicted = (probabilities >= thresholds).astype(np.int8)
    return (
        0.35 * f1_score(y_true, predicted, average="micro", zero_division=0)
        + 0.35 * f1_score(y_true, predicted, average="macro", zero_division=0)
        + 0.30 * accuracy_score(y_true, predicted)
    )


def _best_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> list[float]:
    """Tune per-label thresholds while accounting for exact multi-label accuracy."""
    candidates = np.arange(0.20, 0.801, 0.025)
    thresholds = np.full(len(LABELS), 0.5, dtype=float)
    for _ in range(3):
        for index in range(len(LABELS)):
            best_threshold = float(thresholds[index])
            best_score = _threshold_objective(y_true, probabilities, thresholds)
            for candidate in candidates:
                trial = thresholds.copy()
                trial[index] = candidate
                score = _threshold_objective(y_true, probabilities, trial)
                if score > best_score + 1e-12 or (
                    abs(score - best_score) <= 1e-12
                    and abs(float(candidate) - 0.5) < abs(best_threshold - 0.5)
                ):
                    best_score = float(score)
                    best_threshold = float(candidate)
            thresholds[index] = best_threshold
    return thresholds.tolist()


def _split_for_thresholds(
    sentences: list[str], labels: np.ndarray, *,
    random_state: int = 42, max_iter: int = 80,
) -> list[float]:
    """Calibrate thresholds on an internal split, never on the held-out fold."""
    x_train, x_valid, y_train, y_valid = train_test_split(
        sentences, labels, test_size=0.15, random_state=random_state, shuffle=True,
    )
    calibration_model = build_neural_pipeline(
        max_iter=max_iter, random_state=random_state,
    )
    calibration_model.fit(x_train, y_train)
    return _best_thresholds(y_valid, np.asarray(calibration_model.predict_proba(x_valid)))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0,
    )
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "average_predicted_labels": float(np.mean(np.sum(y_pred, axis=1))),
        "average_true_labels": float(np.mean(np.sum(y_true, axis=1))),
        "per_class_precision": {
            label: float(precision[i]) for i, label in enumerate(LABELS)
        },
        "per_class_recall": {
            label: float(recall[i]) for i, label in enumerate(LABELS)
        },
        "per_class_f1": {
            label: float(class_f1[i]) for i, label in enumerate(LABELS)
        },
        "samples": int(len(y_true)),
    }


def _peak_rss_megabytes() -> float | None:
    """Return process peak resident memory where the platform exposes it."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, AttributeError):
        return None
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(float(peak) / divisor, 2)


def evaluate_neural_five_fold(
    data_dir: Path | None = None, *, max_iter: int = 80,
) -> dict[str, Any]:
    """Evaluate with each official fold held out exactly once."""
    folds = load_all_folds(data_dir)
    all_true, all_predicted, fold_results = [], [], []
    for test_index, test_fold in enumerate(folds):
        training = pd.concat(
            [fold for i, fold in enumerate(folds) if i != test_index],
            ignore_index=True,
        )
        x_train = training["sentence"].tolist()
        y_train = training[LABELS].to_numpy(dtype=np.int8)
        thresholds = _split_for_thresholds(
            x_train, y_train, random_state=42 + test_index, max_iter=max_iter,
        )
        model = build_neural_pipeline(max_iter=max_iter, random_state=42 + test_index)
        model.fit(x_train, y_train)
        probabilities = np.asarray(model.predict_proba(test_fold["sentence"].tolist()))
        predicted = (probabilities >= np.asarray(thresholds)).astype(np.int8)
        truth = test_fold[LABELS].to_numpy(dtype=np.int8)
        all_true.append(truth)
        all_predicted.append(predicted)
        fold_results.append({
            "fold": test_index + 1,
            "thresholds": thresholds,
            "metrics": _metrics(truth, predicted),
            "training_iterations": int(model.named_steps["neural"].n_iter_),
        })
    return {
        "aggregate": _metrics(np.vstack(all_true), np.vstack(all_predicted)),
        "folds": fold_results,
    }


def train_neural_model(
    data_dir: Path | None = None, *, max_iter: int = 80,
) -> dict[str, Any]:
    """Evaluate, calibrate, fit the final model, and save a compressed artifact."""
    folds = load_all_folds(data_dir)
    dataset = pd.concat(folds, ignore_index=True)
    sentences = dataset["sentence"].tolist()
    labels = dataset[LABELS].to_numpy(dtype=np.int8)
    started = time.perf_counter()
    cross_validation = evaluate_neural_five_fold(data_dir, max_iter=max_iter)
    thresholds = _split_for_thresholds(
        sentences, labels, random_state=2027, max_iter=max_iter,
    )
    model = build_neural_pipeline(max_iter=max_iter)
    model.fit(sentences, labels)
    V2_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model, "labels": list(LABELS), "thresholds": thresholds,
        "architecture": (
            "Character TF-IDF (1-3, max 20k features) + "
            "64-unit ReLU MLP + multi-label sigmoid outputs"
        ),
        "task": "CMLGED four-label sentence-level classification",
        "version": "2.0.1",
    }
    joblib.dump(artifact, V2_MODEL_PATH, compress=3)
    elapsed = time.perf_counter() - started
    size = V2_MODEL_PATH.stat().st_size
    metrics = {
        "project": "SinoGrammar AI", "version": "2.0.1-neural-classifier",
        "dataset": "CMLGED", "dataset_rows": int(len(dataset)),
        "labels": list(LABELS), "model": artifact["architecture"],
        "training": {
            "max_iter": max_iter,
            "final_iterations": int(model.named_steps["neural"].n_iter_),
            "elapsed_seconds_including_cross_validation": round(elapsed, 2),
            "artifact_bytes": int(size),
            "artifact_megabytes": round(size / (1024 * 1024), 2),
            "process_peak_rss_megabytes": _peak_rss_megabytes(),
        },
        "cross_validation": cross_validation,
        "validation_tuned_thresholds": dict(zip(LABELS, thresholds, strict=True)),
        "limitations": [
            "This version performs sentence-level classification only.",
            "CMLGED has no exact error-span annotations or corrected sentence targets.",
            "No correction or localization claim is made by this model.",
            "The corpus contains Traditional Chinese learner writing from Taiwan.",
            "A negative prediction is not proof that a sentence is error-free.",
        ],
    }
    V2_METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return metrics


def load_v2_artifact(path: Path = V2_MODEL_PATH) -> dict[str, Any]:
    """Load and validate the separately versioned v2 model."""
    if not path.is_file():
        raise FileNotFoundError(
            "The v2 neural model is not built yet. Run "
            "python -m scripts.train_v2_neural first."
        )
    artifact = joblib.load(path)
    required = {"model", "labels", "thresholds", "architecture", "version"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("The v2 model artifact has an invalid schema.")
    if artifact["labels"] != LABELS or len(artifact["thresholds"]) != len(LABELS):
        raise ValueError("The v2 artifact has incompatible labels or thresholds.")
    return artifact


def predict_v2(artifact: dict[str, Any], sentences: list[str]) -> list[dict[str, Any]]:
    """Return predicted categories and raw scores, not certainty claims."""
    cleaned = [str(sentence).strip() for sentence in sentences]
    if not cleaned or any(not sentence for sentence in cleaned):
        raise ValueError("Provide at least one non-empty sentence.")
    probabilities = np.asarray(artifact["model"].predict_proba(cleaned))
    thresholds = np.asarray(artifact["thresholds"], dtype=float)
    predictions = probabilities >= thresholds
    return [
        {
            "labels": [
                label for label, selected in zip(LABELS, row, strict=True)
                if bool(selected)
            ],
            "scores": {
                label: float(score)
                for label, score in zip(LABELS, score_row, strict=True)
            },
        }
        for row, score_row in zip(predictions, probabilities, strict=True)
    ]
