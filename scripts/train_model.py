"""Train, evaluate, and persist the SinoGrammar AI model."""
import json

from src.data import download_dataset
from src.model import MODEL_PATH, METRICS_PATH, train_final_model


def main() -> None:
    download_dataset()
    results = train_final_model()
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
