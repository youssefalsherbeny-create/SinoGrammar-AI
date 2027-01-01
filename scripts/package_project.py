"""Build a clean VS Code-ready ZIP containing source, model, and metrics."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_PATH = ARTIFACTS_DIR / "SinoGrammar-AI-VSCode.zip"

INCLUDE_FILES = [
    "app.py",
    "requirements.txt",
    "requirements-dev.txt",
    "README.md",
    "START_HERE.txt",
    "LICENSE",
    ".gitignore",
    "pyproject.toml",
    "render.yaml",
    "DEPLOYMENT.md",
]
INCLUDE_DIRS = [
    ".github/workflows",
    ".streamlit",
    ".vscode",
    "scripts",
    "src",
    "tests",
]
MODEL_FILES = [
    "artifacts/sinogrammar_model.joblib",
    "artifacts/metrics.json",
]


def package_project() -> Path:
    """Package only the files needed to inspect, run, and reproduce the project."""
    missing = [
        relative
        for relative in MODEL_FILES
        if not (PROJECT_ROOT / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Cannot package project; missing trained outputs: " + ", ".join(missing)
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    included: list[Path] = [
        PROJECT_ROOT / relative
        for relative in INCLUDE_FILES + MODEL_FILES
        if (PROJECT_ROOT / relative).is_file()
    ]
    for directory in INCLUDE_DIRS:
        root = PROJECT_ROOT / directory
        if root.exists():
            included.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and ".pytest_cache" not in path.parts
                and ".ruff_cache" not in path.parts
            )

    with ZipFile(OUTPUT_PATH, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(included)):
            relative = path.relative_to(PROJECT_ROOT)
            archive.write(path, Path("SinoGrammar-AI") / relative)

    return OUTPUT_PATH


def main() -> None:
    output = package_project()
    print(f"VS Code project package created: {output}")
    print(f"Package size: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
