"""Download and validate the official CMLGED dataset."""
from src.data import download_dataset


def main() -> None:
    paths = download_dataset()
    print(f"Downloaded and validated {len(paths)} official CMLGED folds.")
    for path in paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
