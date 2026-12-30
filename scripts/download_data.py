from src.data import download_dataset

if __name__ == "__main__":
    paths = download_dataset()
    print(f"Downloaded and validated {len(paths)} official CMLGED folds.")
    for path in paths:
        print(path)
