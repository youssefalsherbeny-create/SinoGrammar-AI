"""Download and validate the official CMLGED five-fold dataset."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ["M", "R", "S", "W"]
REQUIRED_COLUMNS = ["id", "sentence", *LABELS]
DATASET_BASE_URL = "https://raw.githubusercontent.com/NYCU-NLP/CMLGED/main"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"


class DatasetError(RuntimeError):
    """Raised when dataset download or validation fails."""


def load_fold(path: Path) -> pd.DataFrame:
    """Read one fold and validate schema, sentences, and binary labels."""
    try:
        frame = pd.read_csv(path, dtype={"id": "string"})
    except Exception as exc:
        raise DatasetError(f"Could not read {path}: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetError(f"{path} is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise DatasetError(f"{path} contains no rows.")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["sentence"] = frame["sentence"].fillna("").astype(str).str.strip()
    if (frame["sentence"] == "").any():
        raise DatasetError(f"{path} contains empty sentences.")

    for label in LABELS:
        values = pd.to_numeric(frame[label], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise DatasetError(
                f"{path} has invalid values in label {label}; expected 0 or 1."
            )
        frame[label] = values.astype("int8")

    if (frame[LABELS].sum(axis=1) == 0).any():
        raise DatasetError(f"{path} contains a row with no annotated error type.")
    return frame


def _download_fold(url: str, destination: Path, fold_number: int) -> None:
    """Download to a temporary file and atomically replace the destination."""
    request = Request(url, headers={"User-Agent": "SinoGrammar-AI/1.0"})
    temporary_path: Path | None = None
    try:
        with urlopen(request, timeout=45) as response:
            payload = response.read()
        if not payload:
            raise DatasetError(f"Downloaded fold {fold_number} is empty.")

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(payload)
            temporary_path = Path(temporary_file.name)

        load_fold(temporary_path)
        os.replace(temporary_path, destination)
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(
            f"Could not download or validate fold {fold_number}: {exc}"
        ) from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def download_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    force: bool = False,
) -> list[Path]:
    """Download and validate all five official folds."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for number in range(1, 6):
        path = data_dir / f"CMLGED{number}.txt"
        if force or not path.exists() or path.stat().st_size == 0:
            url = f"{DATASET_BASE_URL}/CMLGED{number}.txt"
            _download_fold(url, path, number)
        load_fold(path)
        paths.append(path)

    return paths


def load_all_folds(data_dir: Path | None = None) -> list[pd.DataFrame]:
    """Load the five validated folds from the configured data directory."""
    directory = data_dir or DEFAULT_DATA_DIR
    paths = [directory / f"CMLGED{index}.txt" for index in range(1, 6)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise DatasetError(
            "Missing dataset files. Run 'python -m scripts.download_data' first: "
            + ", ".join(missing)
        )
    return [load_fold(path) for path in paths]
