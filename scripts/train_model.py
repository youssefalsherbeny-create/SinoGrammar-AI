import json
from src.data import download_dataset
from src.model import train_final_model

if __name__ == "__main__":
    download_dataset()
    results = train_final_model()
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("Model and measured metrics saved under artifacts/.")
