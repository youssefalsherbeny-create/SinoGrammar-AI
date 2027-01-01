"""Train and evaluate the isolated v2 neural classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import download_dataset
from src.v2_neural import train_neural_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the compact SinoGrammar AI v2 neural classifier."
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-iter", type=int, default=80)
    args = parser.parse_args()
    data_dir = args.data_dir
    if data_dir is None:
        paths = download_dataset()
        data_dir = paths[0].parent
    if data_dir is not None:
        data_dir = Path(data_dir)
    metrics = train_neural_model(data_dir=data_dir, max_iter=args.max_iter)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
