"""Download and validate the official CMLGED five-fold dataset."""
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd

LABELS = ["M", "R", "S", "W"]
REQUIRED_COLUMNS = ["id", "sentence", *LABELS]
DATASET_BASE_URL = "https://raw.githubusercontent.com/NYCU-NLP/CMLGED/main"
DEFAULT_DATA_DIR = Path("data/raw")


class DatasetError(RuntimeError):
    """Raised when dataset download or validation fails."""


def load_fold(path: Path) -> pd.DataFrame:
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
            raise DatasetError(f"{path} has invalid values in label {label}; expected 0 or 1.")
        frame[label] = values.astype("int8")
    if (frame[LABELS].sum(axis=1) == 0).any():
        raise DatasetError(f"{path} contains a row with no annotated error type.")
    return frame


def download_dataset(data_dir: Path = DEFAULT_DATA_DIR, force: bool = False) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(1, 6):
        path = data_dir / f"CMLGED{number}.txt"
        if force or not path.exists() or path.stat().st_size == 0:
            url = f"{DATASET_BASE_URL}/CMLGED{number}.txt"
            request = Request(url, headers={"User-Agent": "SinoGrammar-AI/1.0"})
            try:
                with urlopen(request, timeout=45) as response:
                    payload = response.read()
            except Exception as exc:
                raise DatasetError(f"Could not download fold {number}: {exc}") from exc
            if not payload:
                raise DatasetError(f"Downloaded fold {number} is empty.")
            path.write_bytes(payload)
        load_fold(path)
        paths.append(path)
    return paths


def load_all_folds(data_dir: Path = DEFAULT_DATA_DIR) -> list[pd.DataFrame]:
    paths = [data_dir / f"CMLGED{i}.txt" for i in range(1, 6)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise DatasetError("Missing dataset files. Run scripts/download_data.py first: " + ", ".join(missing))
    return [load_fold(path) for path in paths]
