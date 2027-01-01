"""Lightweight neural multi-label classifier for SinoGrammar AI v2."""
from __future__ import annotations

import hashlib
import hmac
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, hamming_loss, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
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


def _best_precision_thresholds(
    y_true: np.ndarray, probabilities: np.ndarray,
) -> list[float]:
    """Tune each label for F0.5, giving precision more weight than recall."""
    if y_true.ndim != 2 or probabilities.shape != y_true.shape:
        raise ValueError("Truth and probability arrays must have the same 2D shape.")
    thresholds: list[float] = []
    candidates = np.arange(0.10, 0.951, 0.025)
    for index in range(y_true.shape[1]):
        best_threshold, best_score = 0.5, -1.0
        for threshold in candidates:
            predicted = (probabilities[:, index] >= threshold).astype(np.int8)
            score = fbeta_score(
                y_true[:, index], predicted, beta=0.5, zero_division=0,
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12
                and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
            ):
                best_score, best_threshold = float(score), float(threshold)
        thresholds.append(best_threshold)
    return thresholds


def _calibrated_thresholds(
    y_true: np.ndarray, probabilities: np.ndarray,
) -> list[float]:
    """Apply a small shared threshold offset to control multi-label overprediction.

    A per-label F0.5 threshold is first selected. A single shared offset is then
    chosen to balance macro F0.5, exact-set accuracy and predicted label count.
    This is cheaper and less prone to unstable coordinate-search interactions
    than independently optimizing four thresholds against exact-set accuracy.
    """
    base = np.asarray(_best_precision_thresholds(y_true, probabilities), dtype=float)
    best_score: tuple[float, float, float, float] | None = None
    best_thresholds: np.ndarray | None = None
    for offset in np.arange(0.0, 0.501, 0.05):
        thresholds = np.clip(base + offset, 0.05, 0.99)
        predicted = (probabilities >= thresholds).astype(np.int8)
        macro_f05 = float(fbeta_score(
            y_true, predicted, beta=0.5, average="macro", zero_division=0,
        ))
        exact = float(accuracy_score(y_true, predicted))
        count_gap = abs(
            float(np.mean(np.sum(predicted, axis=1)))
            - float(np.mean(np.sum(y_true, axis=1)))
        )
        harmonic = (
            2.0 * macro_f05 * exact / (macro_f05 + exact)
            if macro_f05 + exact > 0 else 0.0
        )
        score = (harmonic - 0.01 * count_gap, exact, macro_f05, -count_gap)
        if best_score is None or score > best_score:
            best_score = score
            best_thresholds = thresholds.copy()
    if best_thresholds is None:
        raise RuntimeError("Threshold calibration did not produce thresholds.")
    return [float(value) for value in best_thresholds]

def _grouped_validation_split(
    sentences: list[str], labels: np.ndarray, *, random_state: int,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Split by normalized sentence so duplicate text cannot cross calibration sets."""
    if len(sentences) != len(labels) or len(sentences) < 4:
        raise ValueError("Calibration requires matching sentence/label rows.")
    groups = np.asarray([normalize_v2_text(sentence) for sentence in sentences])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=random_state,
    )
    train_indices, valid_indices = next(
        splitter.split(np.zeros(len(sentences)), labels, groups=groups)
    )
    train_groups = set(groups[train_indices])
    valid_groups = set(groups[valid_indices])
    if train_groups.intersection(valid_groups):
        raise RuntimeError("Duplicate sentence leakage detected in calibration split.")
    return (
        [sentences[i] for i in train_indices],
        [sentences[i] for i in valid_indices],
        labels[train_indices],
        labels[valid_indices],
    )


def _split_for_thresholds(
    sentences: list[str], labels: np.ndarray, *,
    random_state: int = 42, max_iter: int = 80,
) -> list[float]:
    """Calibrate precision-oriented thresholds without duplicate sentence leakage."""
    x_train, x_valid, y_train, y_valid = _grouped_validation_split(
        sentences, labels, random_state=random_state,
    )
    calibration_model = build_neural_pipeline(
        max_iter=max_iter, random_state=random_state,
    )
    calibration_model.fit(x_train, y_train)
    probabilities = np.asarray(calibration_model.predict_proba(x_valid))
    return _calibrated_thresholds(y_valid, probabilities)

def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0,
    )
    micro_precision, micro_recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0,
    )
    macro_precision, macro_recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0,
    )
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f0_5": float(fbeta_score(y_true, y_pred, beta=0.5, average="macro", zero_division=0)),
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
        "per_class_f0_5": {
            label: float(fbeta_score(y_true[:, i], y_pred[:, i], beta=0.5, zero_division=0))
            for i, label in enumerate(LABELS)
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
        "version": "2.0.2",
    }
    joblib.dump(artifact, V2_MODEL_PATH, compress=3)
    model_checksum = hashlib.sha256(V2_MODEL_PATH.read_bytes()).hexdigest()
    checksum_path = V2_MODEL_PATH.with_suffix(V2_MODEL_PATH.suffix + ".sha256")
    checksum_path.write_text(
        f"{model_checksum}  {V2_MODEL_PATH.name}\n", encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    size = V2_MODEL_PATH.stat().st_size
    metrics = {
        "project": "SinoGrammar AI", "version": "2.0.2-neural-classifier",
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
        "model_sha256": model_checksum,
        "threshold_objective": "Per-label F0.5 thresholds with a shared offset selected to balance macro F0.5, exact-set accuracy and predicted-label-count calibration; duplicate normalized sentences are grouped during calibration.",
        "validation_tuned_thresholds": dict(zip(LABELS, thresholds, strict=True)),
        "limitations": [
            "This version performs sentence-level classification only.",
            "CMLGED has no exact error-span annotations or corrected sentence targets.",
            "No correction or localization claim is made by this model.",
            "Thresholds favor precision to reduce false-positive category predictions; this may reduce recall.",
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
    checksum_path = path.with_suffix(path.suffix + ".sha256")
    if not checksum_path.is_file():
        raise ValueError("The v2 model SHA-256 checksum file is missing.")
    expected_checksum = checksum_path.read_text(encoding="utf-8").split()[0]
    actual_checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if not hmac.compare_digest(actual_checksum, expected_checksum):
        raise ValueError("The v2 model SHA-256 checksum does not match.")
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
