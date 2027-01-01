"""Create a lightweight, reproducible ZIP of the v2 preview project.

The package includes source, documentation, pinned dependencies, tests, the
trained v2 model and its metrics. It excludes raw datasets, virtual environments,
caches, Git metadata, and the separate v1 model binary.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "SinoGrammar-AI-v2-preview.zip"
EXCLUDED_PARTS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".mypy_cache", ".tox", "node_modules", "data", "dist",
}
EXCLUDED_FILES = {".env", ".env.local", "secrets.toml", "sinogrammar_model.joblib"}
REQUIRED = [
    ROOT / "app_v2.py",
    ROOT / "src" / "v2_neural.py",
    ROOT / "artifacts" / "v2" / "sinogrammar_neural_v2.joblib",
    ROOT / "artifacts" / "v2" / "sinogrammar_neural_v2.joblib.sha256",
    ROOT / "artifacts" / "v2" / "metrics.json",
    ROOT / "requirements.txt",
]

def main() -> None:
    missing = [p.relative_to(ROOT).as_posix() for p in REQUIRED if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required v2 package files are missing: " + ", ".join(missing))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            if path.name in EXCLUDED_FILES or path.suffix in {".pyc", ".pyo"}:
                continue
            archive.write(path, relative.as_posix())
    with zipfile.ZipFile(OUTPUT, "r") as archive:
        names = set(archive.namelist())
        for required in REQUIRED:
            relative = required.relative_to(ROOT).as_posix()
            if relative not in names:
                raise RuntimeError(f"Package is missing required file: {relative}")
        if any(name.startswith("data/") for name in names):
            raise RuntimeError("Raw dataset files must not be included in the package.")
    print(f"Created {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()